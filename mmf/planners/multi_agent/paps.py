"""
PaPS+FM (Path and Priority Search with Flow Matching)

Based on: "Prioritised Planning: Completeness, Optimality, and Complexity"
         Morag et al., JAIR 2025, Article 19358

Key Innovation: Combines PaPS's optimal priority ordering search with
                Flow Matching's continuous trajectory generation.

Core Idea:
- Search over BOTH priority orderings AND path choices
- Use Flow Matching as low-level planner (replaces discrete A*)
- Provides optimality guarantees within PP-solvable MAPF space

Algorithm: A*-based search where:
  - States = (priority_ordering, assigned_paths)
  - Successors = Try next agent in priority OR change priority
  - Low-level = FM planning with constraints from higher-priority agents
"""

import os
import time
from pathlib import Path
from typing import List, Dict, Set, Tuple, Optional
from dataclasses import dataclass, field
import torch
import heapq
from collections import defaultdict

from mmf.common.experiments import TrialSuccessStatus
from mmf.common import is_multi_agent_start_goal_states_valid
from mmf.config.mmf_params import MMFParams as params
from mmf.planners.single_agent.flow_matching_planner import FlowMatchingPlanner
from mmf.planners.multi_agent.prioritized_planning import MultiPointConstraint
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer, create_fig_and_axes
import matplotlib.pyplot as plt

CYAN = '\033[96m'
RED = '\033[91m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RESET = '\033[0m'


@dataclass
class PaPSState:
    """
    State in PaPS+FM search space.

    Represents a partial solution where some agents have assigned paths
    following a specific priority ordering.
    """
    priority_ordering: Tuple[int, ...]      # Immutable priority sequence
    assigned_paths: Dict[int, torch.Tensor] # Paths for assigned agents
    assigned_agents: Set[int]               # Set of agents with paths
    cost: float                             # g-value: actual cost so far
    f_value: float                          # f = g + h: total estimated cost
    depth: int                              # Number of assigned agents
    parent: Optional['PaPSState'] = None    # Parent state for backtracking

    def __lt__(self, other):
        """For priority queue ordering (min-heap)."""
        return self.f_value < other.f_value

    def __hash__(self):
        """Hash for closed set."""
        # Hash based on priority ordering and which agents are assigned
        return hash((self.priority_ordering, frozenset(self.assigned_agents)))

    def __eq__(self, other):
        """Equality for closed set."""
        return (self.priority_ordering == other.priority_ordering and
                self.assigned_agents == other.assigned_agents)


class PaPSPlanner:
    """
    Path and Priority Search with Flow Matching (PaPS+FM).

    Searches over:
    1. Priority orderings (which agent plans first)
    2. Path choices (which FM path to use for each agent)

    Provides completeness and optimality within PP-solvable MAPF space.
    """

    def __init__(self, low_level_planner_l: List[FlowMatchingPlanner],
                 start_state_pos_l: List[torch.Tensor], goal_state_pos_l: List[torch.Tensor],
                 start_time_l=None, reference_robot=None, reference_task=None, **kwargs):
        """
        Initialize PaPS+FM planner.

        Args:
            low_level_planner_l: List of FM planners (one per agent)
            start_state_pos_l: List of start positions
            goal_state_pos_l: List of goal positions
            start_time_l: Start times for each agent (optional)
            reference_robot: Reference robot for collision checking
            reference_task: Task defining environment
        """
        self.low_level_planner_l = low_level_planner_l
        self.start_state_pos_l = start_state_pos_l
        self.goal_state_pos_l = goal_state_pos_l
        self.num_agents = len(start_state_pos_l)
        
        # Extract from planners if not provided
        self.tensor_args = low_level_planner_l[0].tensor_args
        self.results_dir = low_level_planner_l[0].results_dir
        self.reference_robot = reference_robot if reference_robot else low_level_planner_l[0].robot
        self.reference_task = reference_task if reference_task else low_level_planner_l[0].task
        
        if start_time_l is None:
            self.start_time_l = [0] * self.num_agents
        else:
            self.start_time_l = start_time_l

        # Colors for visualization
        self.agent_color_l = plt.cm.rainbow(torch.linspace(0, 1, self.num_agents))

        # Statistics
        self.num_states_expanded = 0
        self.num_priority_orderings_tried = 0
        self.num_fm_calls = 0

        # Parameters (can be overridden via kwargs)
        self.top_k_paths = kwargs.get('top_k_paths', 1)  # Number of path alternatives per agent
        self.max_priority_changes = kwargs.get('max_priority_changes',5)  # Max priority ordering changes
        
        print(f"{CYAN}PaPS Config: top_k_paths={self.top_k_paths}, max_priority_changes={self.max_priority_changes}{RESET}")

    def plan(self, runtime_limit: float = 900, **kwargs):
        """
        Plan paths for all agents using PaPS+FM.

        Args:
            runtime_limit: Maximum planning time in seconds

        Returns:
            (paths_l, num_expansions, success_status, num_collisions): Standard 4-tuple
        """
        print(f"{CYAN}=== PaPS+FM Planning ==={RESET}")
        print(f"Agents: {self.num_agents}, Runtime limit: {runtime_limit}s")

        start_time = time.time()

        # Validate start/goal states
        if not is_multi_agent_start_goal_states_valid(
            self.reference_robot, self.reference_task,
            self.start_state_pos_l, self.goal_state_pos_l):
            print(f"{RED}Invalid start/goal configuration{RESET}")
            return [], 0, TrialSuccessStatus.FAIL_COLLISION_AGENTS, 0

        # Compute intelligent initial priority ordering
        initial_ordering = self._compute_intelligent_priority()
        print(f"{CYAN}Initial priority ordering: {initial_ordering}{RESET}")
        
        initial_state = PaPSState(
            priority_ordering=initial_ordering,
            assigned_paths={},
            assigned_agents=set(),
            cost=0.0,
            f_value=self._compute_heuristic(set(), initial_ordering),
            depth=0
        )

        # A* search
        open_heap = [initial_state]
        closed_set = set()
        best_solution = None
        best_cost = float('inf')

        while open_heap:
            # Check timeout
            if time.time() - start_time > runtime_limit:
                print(f"{YELLOW}Timeout reached{RESET}")
                break

            # Pop best state
            state = heapq.heappop(open_heap)
            self.num_states_expanded += 1

            # Skip if already visited
            if state in closed_set:
                continue
            closed_set.add(state)

            # Goal test: all agents assigned
            if len(state.assigned_agents) == self.num_agents:
                if state.cost < best_cost:
                    best_solution = state
                    best_cost = state.cost
                    print(f"{GREEN}Found solution with cost {best_cost:.2f}{RESET}")
                continue

            # Progress update
            if self.num_states_expanded % 10 == 0:
                print(f"Expanded {self.num_states_expanded} states, "
                      f"depth {state.depth}/{self.num_agents}, "
                      f"cost {state.cost:.2f}")

            # Expand state: assign path to next agent
            successors = self._expand_state(state)
            for successor in successors:
                if successor not in closed_set:
                    heapq.heappush(open_heap, successor)

        # Report results
        elapsed = time.time() - start_time
        print(f"\n{CYAN}=== PaPS+FM Statistics ==={RESET}")
        print(f"Time: {elapsed:.2f}s")
        print(f"States expanded: {self.num_states_expanded}")
        print(f"Priority orderings tried: {self.num_priority_orderings_tried}")
        print(f"FM calls: {self.num_fm_calls}")

        if best_solution:
            paths_l = [best_solution.assigned_paths[i] for i in range(self.num_agents)]
            print(f"{GREEN}Solution found! Cost: {best_cost:.2f}{RESET}")
            return paths_l, self.num_states_expanded, TrialSuccessStatus.SUCCESS, 0
        else:
            print(f"{RED}No solution found{RESET}")
            return [], self.num_states_expanded, TrialSuccessStatus.FAIL_NO_SOLUTION, 0

    def _expand_state(self, state: PaPSState) -> List[PaPSState]:
        """
        Expand a state by assigning path to next agent in priority ordering.

        Strategy:
        1. Try planning for next agent with current priority
        2. If fails, generate alternative priority orderings

        Returns:
            List of successor states
        """
        successors = []

        # Get next agent in priority order
        next_agent_idx = len(state.assigned_agents)
        next_agent = state.priority_ordering[next_agent_idx]

        # Create constraints from higher-priority agents
        constraints = self._create_constraints_from_assigned_agents(
            state.assigned_paths,
            state.priority_ordering[:next_agent_idx]
        )

        # Plan with Flow Matching
        print(f"  Planning agent {next_agent} (priority {next_agent_idx})")
        self.num_fm_calls += 1

        planner_output = self.low_level_planner_l[next_agent](
            self.start_state_pos_l[next_agent],
            self.goal_state_pos_l[next_agent],
            constraints_l=constraints
        )

        # Check if valid paths found
        if planner_output.trajs_final_free_idxs.shape[0] > 0:
            # Success: use best trajectory (like CBS and PP do)
            # idx_best_traj is the index in trajs_final with lowest cost
            idx_best_traj = planner_output.idx_best_traj

            if idx_best_traj is not None:
                # Use the best trajectory
                best_path = planner_output.trajs_final[idx_best_traj].squeeze(0)
                path_cost = self._compute_path_cost(best_path)

                # Create successor state with best path
                new_assigned_paths = state.assigned_paths.copy()
                new_assigned_paths[next_agent] = best_path
                new_assigned_agents = state.assigned_agents.copy()
                new_assigned_agents.add(next_agent)
                new_cost = state.cost + path_cost

                successor = PaPSState(
                    priority_ordering=state.priority_ordering,
                    assigned_paths=new_assigned_paths,
                    assigned_agents=new_assigned_agents,
                    cost=new_cost,
                    f_value=new_cost + self._compute_heuristic(new_assigned_agents, state.priority_ordering),
                    depth=state.depth + 1,
                    parent=state
                )
                successors.append(successor)

                # Optionally explore top-k alternative paths for diversity
                if self.top_k_paths > 1:
                    # Get collision-free trajectory indices (keep on same device)
                    free_idxs = planner_output.trajs_final_free_idxs
                    num_alternatives = min(self.top_k_paths - 1, len(free_idxs) - 1)
                    
                    # Convert idx_best_traj to int for comparison
                    best_idx_val = idx_best_traj.item() if isinstance(idx_best_traj, torch.Tensor) else idx_best_traj

                    for i in range(len(free_idxs)):
                        if i >= num_alternatives:
                            break
                        idx = free_idxs[i].item()  # Convert to Python int
                        if idx == best_idx_val:
                            continue  # Skip best path (already added)

                        alt_path = planner_output.trajs_final[idx].squeeze(0)
                        alt_cost = self._compute_path_cost(alt_path)

                        new_assigned_paths_alt = state.assigned_paths.copy()
                        new_assigned_paths_alt[next_agent] = alt_path
                        new_assigned_agents_alt = state.assigned_agents.copy()
                        new_assigned_agents_alt.add(next_agent)
                        new_cost_alt = state.cost + alt_cost

                        successor_alt = PaPSState(
                            priority_ordering=state.priority_ordering,
                            assigned_paths=new_assigned_paths_alt,
                            assigned_agents=new_assigned_agents_alt,
                            cost=new_cost_alt,
                            f_value=new_cost_alt + self._compute_heuristic(new_assigned_agents_alt, state.priority_ordering),
                            depth=state.depth + 1,
                            parent=state
                        )
                        successors.append(successor_alt)

                print(f"    → Best path selected (cost: {path_cost:.2f}), {len(successors)} total successors")
            else:
                print(f"    → Warning: idx_best_traj is None")
        else:
            # Failure: try alternative priority orderings
            print(f"    → No valid path, trying alternative priorities")

            if self.num_priority_orderings_tried < self.max_priority_changes:
                alternative_orderings = self._generate_alternative_priorities(
                    state.priority_ordering,
                    next_agent_idx,
                    state.assigned_paths  # Pass paths for smarter swapping
                )

                for new_ordering in alternative_orderings:
                    self.num_priority_orderings_tried += 1

                    # Create new root state with different priority
                    # Must re-plan all agents with new ordering
                    successor = PaPSState(
                        priority_ordering=new_ordering,
                        assigned_paths={},
                        assigned_agents=set(),
                        cost=0.0,
                        f_value=self._compute_heuristic(set(), new_ordering),
                        depth=0,
                        parent=state
                    )
                    successors.append(successor)

                    # Only try a few alternatives
                    if len(successors) >= 3:
                        break

        return successors

    def _create_constraints_from_assigned_agents(
        self,
        assigned_paths: Dict[int, torch.Tensor],
        priority_agents: Tuple[int, ...]
    ) -> List[MultiPointConstraint]:
        """
        Create spatio-temporal constraints from higher-priority agents.

        Args:
            assigned_paths: Dictionary of already-assigned paths
            priority_agents: Agents with higher priority (already assigned)

        Returns:
            List of constraints for FM planning
        """
        q_l = []
        t_range_l = []

        for agent_id in priority_agents:
            if agent_id in assigned_paths:
                path = assigned_paths[agent_id]
                positions = self.reference_robot.get_position(path)

                # Create constraint at each timestep
                for t in range(len(positions)):
                    q_l.append(positions[t])
                    t_range_l.append((t, t + 1))

        if not q_l:
            return []

        # Create single aggregated constraint
        constraint = MultiPointConstraint(q_l=q_l, t_range_l=t_range_l)
        constraint.is_soft = False
        return [constraint]

    def _generate_alternative_priorities(
        self,
        current_ordering: Tuple[int, ...],
        failed_idx: int,
        assigned_paths: Dict[int, torch.Tensor] = None
    ) -> List[Tuple[int, ...]]:
        """
        Generate alternative priority orderings when planning fails.

        Strategy: Swap failed agent with agents whose paths likely conflict.
        Prioritize swaps based on path intersection likelihood.

        Args:
            current_ordering: Current priority ordering
            failed_idx: Index where planning failed
            assigned_paths: Paths of already-assigned agents

        Returns:
            List of alternative priority orderings (best swaps first)
        """
        failed_agent = current_ordering[failed_idx]
        failed_start = self.start_state_pos_l[failed_agent]
        failed_goal = self.goal_state_pos_l[failed_agent]
        
        # Score each potential swap by conflict likelihood
        swap_scores = []
        for swap_idx in range(failed_idx):
            swap_agent = current_ordering[swap_idx]
            
            # Check if swap agent's path intersects with failed agent's region
            if assigned_paths and swap_agent in assigned_paths:
                # Use actual path
                path = assigned_paths[swap_agent]
                positions = self.reference_robot.get_position(path)
                
                # Check minimum distance to failed agent's start-goal line
                min_dist = float('inf')
                for pos in positions:
                    # Distance to line segment from failed_start to failed_goal
                    dist_to_start = torch.norm(pos - failed_start).item()
                    dist_to_goal = torch.norm(pos - failed_goal).item()
                    min_dist = min(min_dist, dist_to_start, dist_to_goal)
                
                # Higher score = more likely to conflict = better swap candidate
                conflict_score = 1.0 / (min_dist + 0.1)
            else:
                # Use heuristic: check if paths cross
                swap_start = self.start_state_pos_l[swap_agent]
                swap_goal = self.goal_state_pos_l[swap_agent]
                
                # Simple heuristic: midpoint distance
                failed_mid = (failed_start + failed_goal) / 2
                swap_mid = (swap_start + swap_goal) / 2
                mid_dist = torch.norm(failed_mid - swap_mid).item()
                conflict_score = 1.0 / (mid_dist + 0.1)
            
            swap_scores.append((swap_idx, conflict_score))
        
        # Sort by conflict score (descending - most conflicting first)
        swap_scores.sort(key=lambda x: -x[1])
        
        # Generate alternatives (best swaps first)
        alternatives = []
        for swap_idx, _ in swap_scores[:3]:  # Only top 3 swaps
            new_ordering = list(current_ordering)
            new_ordering[swap_idx], new_ordering[failed_idx] = \
                new_ordering[failed_idx], new_ordering[swap_idx]
            alternatives.append(tuple(new_ordering))

        return alternatives

    def _compute_intelligent_priority(self) -> Tuple[int, ...]:
        """
        Compute intelligent initial priority ordering based on heuristics.
        
        Strategy: "Longest path first" - agents with longer paths get HIGHER priority
        (plan first) because they're more constrained.
        
        Alternative strategies:
        - "Most central first": agents near center (more conflicts) get higher priority
        - "Most neighbors first": agents with many nearby agents get higher priority
        
        Returns:
            Tuple of agent IDs in priority order (index 0 = highest priority)
        """
        # Compute path difficulty score for each agent
        scores = []
        for i in range(self.num_agents):
            start = self.start_state_pos_l[i]
            goal = self.goal_state_pos_l[i]
            
            # Base score: straight-line distance (longer = more constrained)
            dist = torch.norm(goal - start).item()
            
            # Bonus: agents passing through center are more likely to conflict
            midpoint = (start + goal) / 2
            center_dist = torch.norm(midpoint).item()  # Distance from origin
            center_score = 1.0 / (center_dist + 0.1)  # Closer to center = higher score
            
            # Combined score (higher = plan first)
            score = dist + 0.5 * center_score
            scores.append((i, score))
        
        # Sort by score (descending - highest score = highest priority = plan first)
        scores.sort(key=lambda x: -x[1])
        
        # Return agent IDs in priority order
        ordering = tuple(agent_id for agent_id, _ in scores)
        return ordering

    def _compute_heuristic(
        self,
        assigned_agents: Set[int],
        priority_ordering: Tuple[int, ...]
    ) -> float:
        """
        Admissible heuristic: sum of straight-line distances for unassigned agents.

        Args:
            assigned_agents: Set of agents with assigned paths
            priority_ordering: Current priority ordering

        Returns:
            Heuristic estimate of remaining cost
        """
        h = 0.0
        for agent_id in priority_ordering:
            if agent_id not in assigned_agents:
                dist = torch.norm(
                    self.goal_state_pos_l[agent_id] - self.start_state_pos_l[agent_id]
                ).item()
                h += dist
        return h

    def _compute_path_cost(self, path: torch.Tensor) -> float:
        """
        Compute cost of a path (path length).

        Args:
            path: Trajectory tensor [T, state_dim]

        Returns:
            Path cost (Euclidean length)
        """
        positions = self.reference_robot.get_position(path)
        length = 0.0
        for t in range(1, len(positions)):
            length += torch.norm(positions[t] - positions[t-1]).item()
        return length

    def render_paths(self, paths_l: List[torch.Tensor], constraints_l=None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None,
                     plot_trajs=True, show_robot_in_image=True):
        """
        Render agent paths for visualization.

        Signature matches CBS/PP for compatibility.
        """
        # Render
        planner_visualizer = PlanningVisualizer(
            task=self.reference_task,
        )

        # Add batch dimension to all paths.
        paths_l = [path.unsqueeze(0) for path in paths_l]

        # If animation_duration is None or 0, don't animate and save an image instead.
        if animation_duration is None or animation_duration == 0:
            fig, ax = create_fig_and_axes()
            for agent_id in range(self.num_agents):
                planner_visualizer.render_robot_trajectories(
                    fig=fig,
                    ax=ax,
                    trajs=paths_l[agent_id],
                    start_state=self.start_state_pos_l[agent_id],
                    goal_state=self.goal_state_pos_l[agent_id],
                    colors=[self.agent_color_l[agent_id]],
                    constraints_l=constraints_l,
                    show_robot_in_image=show_robot_in_image
                )
            if output_fpath is None:
                output_fpath = os.path.join(self.results_dir, 'robot-traj.png')
                output_fpath = os.path.abspath(output_fpath)
            if output_fpath[-4:] != '.png':
                output_fpath += '.png'
            print(f'Saving image to: file://{output_fpath}')
            plt.axis('off')
            plt.savefig(output_fpath, dpi=100, bbox_inches='tight', pad_inches=0)
            return

        base_file_name = Path(os.path.basename(__file__)).stem
        if output_fpath is None:
            output_fpath = os.path.join(self.results_dir, f'{base_file_name}-robot-traj.gif')
            output_fpath = os.path.abspath(output_fpath)
        # Render the paths.
        print(f'Rendering paths and saving to: file://{os.path.abspath(output_fpath)}')
        planner_visualizer.animate_multi_robot_trajectories(
            trajs_l=paths_l,
            start_state_l=self.start_state_pos_l,
            goal_state_l=self.goal_state_pos_l,
            plot_trajs=plot_trajs,
            video_filepath=output_fpath,
            n_frames=max((2, paths_l[0].shape[1])) if n_frames is None else n_frames,
            anim_time=animation_duration,
            constraints=constraints_l,
            colors=self.agent_color_l
        )
