"""
LaCAM: Lazy Constraints Addition Search for Multi-Agent Pathfinding
Integrated with Flow Matching

Based on:
- LaCAM (AAAI 2023): https://arxiv.org/abs/2211.13432
- Similar structure to CBS+FM and PP+FM in this codebase

Key differences from CBS:
1. Configuration-based search instead of constraint tree
2. Lazy successor generation - only generate successors when conflicts detected
3. Low-level searches constraints, high-level searches configurations
"""

import time
from pathlib import Path
from typing import List, Dict, Set, Tuple
import torch
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from collections import defaultdict

from torch_robotics.visualizers.planning_visualizer import create_fig_and_axes
from mmf.common.conflicts import Conflict, PointConflict
from mmf.common.constraints import MultiPointConstraint, Constraint
from mmf.common.pretty_print import *
from mmf.common import densify_trajs, is_multi_agent_start_goal_states_valid, global_pad_paths
from mmf.config.mmf_params import MMFParams as params
from mmf.common.experiments import TrialSuccessStatus
from mmf.planners.single_agent.flow_matching_planner import FlowMatchingPlanner


@dataclass
class Configuration:
    """
    A configuration represents a joint state of all agents at a specific timestep.

    In LaCAM, we search over configurations rather than constraint trees.
    Each configuration includes:
    - positions: Current positions of all agents
    - timestep: Global timestep
    - parent: Previous configuration
    - g_cost: Cost from start
    - constraints: Lazy constraints for this configuration
    """
    positions: List[torch.Tensor]  # List of position tensors [x, y] for each agent
    timestep: int
    parent: 'Configuration' = None
    g_cost: float = 0.0
    constraints: Dict[int, List[Constraint]] = field(default_factory=dict)
    visited_count: int = 0  # For lazy successor generation

    def __hash__(self):
        """Hash based on positions, timestep, and constraints."""
        pos_tuple = tuple(tuple(p.cpu().numpy().flatten()) for p in self.positions)
        # Include constraints in hash to differentiate configurations with same positions but different constraints
        constraint_tuple = tuple(
            (agent_id, len(constraints))
            for agent_id, constraints in sorted(self.constraints.items())
        )
        return hash((pos_tuple, self.timestep, constraint_tuple))

    def __eq__(self, other):
        """Equality based on positions and timestep."""
        if not isinstance(other, Configuration):
            return False
        if self.timestep != other.timestep:
            return False
        for p1, p2 in zip(self.positions, other.positions):
            if not torch.allclose(p1, p2, atol=1e-6):
                return False
        return True

    def is_goal(self, goal_positions: List[torch.Tensor], threshold: float = 0.05) -> bool:
        """Check if all agents reached their goals."""
        for pos, goal in zip(self.positions, goal_positions):
            if torch.norm(pos - goal) > threshold:
                return False
        return True


class LaCAM:
    """
    LaCAM (Lazy Constraints Addition Search) for Multi-Agent Pathfinding.

    Integrated with Flow Matching for continuous trajectory generation.

    Algorithm:
    1. High-level: Search configurations (joint states of all agents)
    2. Low-level: Generate paths using FM, apply lazy constraints
    3. Lazy successor generation: Only generate successors when revisiting configurations
    """

    def __init__(self,
                 low_level_planner_l: List[FlowMatchingPlanner],
                 start_l: List[torch.Tensor],
                 goal_l: List[torch.Tensor],
                 start_time_l: List[int] = None,
                 reference_robot=None,
                 reference_task=None,
                 **kwargs):
        """
        Initialize LaCAM planner.

        Args:
            low_level_planner_l: List of FM planners (one per agent)
            start_l: List of start positions
            goal_l: List of goal positions
            start_time_l: List of start times (optional)
            reference_robot: Robot model for collision checking
            reference_task: Task environment
        """
        self.low_level_planner_l = low_level_planner_l
        self.num_agents = len(start_l)
        self.start_state_pos_l = start_l
        self.goal_state_pos_l = goal_l

        if start_time_l is None:
            self.start_time_l = [0] * self.num_agents
        else:
            self.start_time_l = start_time_l

        # Reference robot and task
        if reference_robot is None:
            self.reference_robot = self.low_level_planner_l[0].robot
        else:
            self.reference_robot = reference_robot

        if reference_task is None:
            self.reference_task = self.low_level_planner_l[0].task
        else:
            self.reference_task = reference_task

        self.tensor_args = self.low_level_planner_l[0].tensor_args
        self.results_dir = self.low_level_planner_l[0].results_dir

        # Visualization
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))

        # Validate start/goal states
        if not is_multi_agent_start_goal_states_valid(
            self.reference_robot,
            self.reference_task,
            self.start_state_pos_l,
            self.goal_state_pos_l
        ):
            raise ValueError('Start or goal states are invalid (collision or out of bounds)')

        # LaCAM-specific parameters
        self.max_expansions = 10000
        self.max_revisits = 5  # Max times to revisit a configuration before full expansion
        self.planning_horizon = 64  # FM trajectory horizon

        # Statistics
        self.num_expansions = 0
        self.num_replans = 0

        print(GREEN + f'LaCAM initialized: {self.num_agents} agents' + RESET)
        print(CYAN + f'Max expansions: {self.max_expansions}, Max revisits: {self.max_revisits}' + RESET)

    def plan(self, runtime_limit: float = 120.0):
        """
        Main planning loop for LaCAM.

        Returns:
            Tuple of (paths_l, num_expansions, status, num_collisions)
            - paths_l: List of agent trajectories
            - num_expansions: Number of search expansions
            - status: TrialSuccessStatus
            - num_collisions: Number of collisions (0 for LaCAM)
        """
        start_time = time.time()
        print(CYAN + 'Starting LaCAM planning...' + RESET)

        # Initialize starting configuration
        start_config = Configuration(
            positions=self.start_state_pos_l.copy(),
            timestep=0,
            parent=None,
            g_cost=0.0
        )

        # Priority queue (open list) - sorted by g_cost
        open_list = [start_config]
        closed_set: Set[Configuration] = set()

        # Configuration visit counter for lazy expansion
        visit_counter: Dict[Configuration, int] = defaultdict(int)

        # Main search loop
        while open_list and time.time() - start_time < runtime_limit:
            # Pop configuration with lowest cost
            open_list.sort(key=lambda c: c.g_cost)
            current_config = open_list.pop(0)

            self.num_expansions += 1

            if self.num_expansions % 10 == 0:
                print(f'Expansions: {self.num_expansions}, Open: {len(open_list)}, '
                      f'Cost: {current_config.g_cost:.2f}, t={current_config.timestep}')

            # Check if goal reached
            if current_config.is_goal(self.goal_state_pos_l):
                print(GREEN + f'Goal found! Expansions: {self.num_expansions}' + RESET)
                paths = self._reconstruct_paths(current_config)
                planning_time = time.time() - start_time

                return (
                    paths,  # paths_l
                    self.num_expansions,  # num_ct_expansions
                    TrialSuccessStatus.SUCCESS,  # trial_success_status
                    0  # num_collisions_in_solution (0 for collision-free LaCAM solution)
                )

            # Skip if already visited
            if current_config in closed_set:
                continue

            closed_set.add(current_config)
            visit_counter[current_config] += 1

            # Generate successors (lazy expansion based on visit count)
            successors = self._generate_successors_lazy(
                current_config,
                visit_counter[current_config]
            )

            # Debug: print successor info
            if self.num_expansions % 10 == 0 or len(successors) == 0:
                print(f"  Generated {len(successors)} successors, conflicts detected")

            # Add successors to open list
            for successor in successors:
                if successor not in closed_set:
                    open_list.append(successor)

            # Check expansion limit
            if self.num_expansions >= self.max_expansions:
                print(RED + f'Max expansions reached ({self.max_expansions})' + RESET)
                break

        # Planning failed
        planning_time = time.time() - start_time
        print(RED + f'LaCAM failed. Time: {planning_time:.2f}s, Expansions: {self.num_expansions}' + RESET)

        return (
            [],  # paths_l (empty)
            self.num_expansions,  # num_ct_expansions
            TrialSuccessStatus.FAIL_RUNTIME_LIMIT,  # trial_success_status
            -1  # num_collisions_in_solution (-1 indicates failure)
        )

    def _generate_successors_lazy(self, config: Configuration, visit_count: int) -> List[Configuration]:
        """
        Generate successor configurations using lazy expansion.

        LaCAM's key idea: Only generate a subset of successors based on visit count.
        - First visit: Generate 1 successor per agent
        - Second visit: Generate more combinations
        - After max_revisits: Full expansion

        Args:
            config: Current configuration
            visit_count: Number of times this configuration was visited

        Returns:
            List of successor configurations
        """
        successors = []

        # Determine how many agent combinations to explore
        if visit_count <= self.max_revisits:
            # Lazy: Only replan a subset of agents
            num_agents_to_replan = min(visit_count, self.num_agents)
        else:
            # Full expansion after max revisits
            num_agents_to_replan = self.num_agents

        # Generate paths for all agents
        new_paths = []
        for agent_id in range(self.num_agents):
            # Apply constraints if any
            constraints = config.constraints.get(agent_id, [])

            # Plan from current position to goal
            result = self._plan_single_agent(
                agent_id,
                constraints,
                start_pos=config.positions[agent_id]
            )

            if result['success']:
                new_paths.append(result['trajectory'])
            else:
                # Planning failed for this agent - create wait trajectory
                # Use same state repeated for full horizon
                current_state = torch.zeros(self.planning_horizon, 4, **self.tensor_args)
                current_state[:, :2] = config.positions[agent_id]  # Set position
                new_paths.append(current_state)

        # Check for conflicts
        conflicts = self._get_conflicts_from_paths(new_paths)

        num_constrained_agents = len([k for k, v in config.constraints.items() if len(v) > 0])
        print(f"  Config t={config.timestep}: {len(conflicts)} conflicts detected, {num_constrained_agents} agents have constraints")

        if len(conflicts) == 0:
            # No conflicts - create successor and return
            # Extract next timestep positions (handle single timestep paths)
            new_positions = []
            for path in new_paths:
                # Remove batch dimension if present
                while path.ndim > 2:
                    path = path.squeeze(0)

                # Get next position (or current if path too short)
                if len(path) > 1:
                    new_positions.append(path[1, :2])  # Next timestep, position only
                else:
                    new_positions.append(path[0, :2])  # Stay at current position

            successor = Configuration(
                positions=new_positions,
                timestep=config.timestep + 1,
                parent=config,
                g_cost=config.g_cost + self._compute_step_cost(new_paths),
                constraints=config.constraints.copy()
            )
            successors.append(successor)
        else:
            # Conflicts detected - generate constrained successors (lazy)
            # For first few visits, only constrain first conflicting agent
            # For later visits, constrain more agents
            conflict = conflicts[0]  # Take first conflict
            agent_ids = conflict.agent_ids

            for agent_id in agent_ids[:num_agents_to_replan]:
                # Create successor with constraint for this agent
                new_config = Configuration(
                    positions=config.positions.copy(),
                    timestep=config.timestep,
                    parent=config.parent,
                    g_cost=config.g_cost,
                    constraints={k: v.copy() for k, v in config.constraints.items()}
                )

                # Add constraint to avoid conflict location
                constraint = self._create_constraint_from_conflict(conflict, agent_id)
                if agent_id not in new_config.constraints:
                    new_config.constraints[agent_id] = []
                new_config.constraints[agent_id].append(constraint)

                print(f"    Creating constrained successor for agent {agent_id}, total constraints: {len(new_config.constraints[agent_id])}")

                successors.append(new_config)

        return successors

    def _plan_single_agent(self, agent_id: int, constraints: List[Constraint], start_pos: torch.Tensor = None) -> Dict:
        """
        Plan for a single agent using Flow Matching with constraints.

        Args:
            agent_id: Agent index
            constraints: List of constraints to apply
            start_pos: Override start position (default: use initial start)

        Returns:
            result: Dict with 'success' and 'trajectory'
        """
        planner = self.low_level_planner_l[agent_id]
        self.num_replans += 1

        # Use override start if provided
        if start_pos is None:
            start_pos = self.start_state_pos_l[agent_id]

        # Set constraints in the planner
        # Pass constraints directly (FM planner handles MultiPointConstraint objects)
        constraints_list = constraints if constraints else []

        try:
            # Update planner's stored start/goal (required by FM planner validation)
            planner.start_state_pos = start_pos
            planner.goal_state_pos = self.goal_state_pos_l[agent_id]
            planner.task.start_state_pos = start_pos
            planner.task.goal_state_pos = self.goal_state_pos_l[agent_id]

            # Call the planner (it's callable via __call__)
            planner_output = planner(
                start_pos,
                self.goal_state_pos_l[agent_id],
                constraints_l=constraints_list
            )

            # Check if planning succeeded
            if planner_output.trajs_final_free_idxs.shape[0] > 0:
                # Extract best trajectory
                best_idx = planner_output.trajs_final_free_idxs[0]
                trajectory = planner_output.trajs_final_free[best_idx]  # Shape: [H, state_dim]

                return {
                    'success': True,
                    'trajectory': trajectory
                }
        except Exception as e:
            print(RED + f'Planning failed for agent {agent_id}: {e}' + RESET)

        return {'success': False, 'trajectory': None}

    def _get_conflicts_from_paths(self, paths: List[torch.Tensor]) -> List[Conflict]:
        """
        Detect conflicts between agent paths.

        Args:
            paths: List of trajectories, each shape [H, state_dim]

        Returns:
            List of conflicts
        """
        conflicts = []

        # Get positions from paths
        paths_pos_l = [self.reference_robot.get_position(path) for path in paths]

        # Handle batch dimension if present
        paths_pos_l_squeezed = []
        for path_pos in paths_pos_l:
            # Remove batch dimension if it exists
            while path_pos.ndim > 2:
                path_pos = path_pos.squeeze(0)
            paths_pos_l_squeezed.append(path_pos)

        # Pad paths to same length
        max_len = max(len(p) for p in paths_pos_l_squeezed)
        paths_pos_l_padded = []
        for path_pos in paths_pos_l_squeezed:
            if len(path_pos) < max_len:
                # Pad with last position
                padding = path_pos[-1:].repeat(max_len - len(path_pos), 1)
                path_pos = torch.cat([path_pos, padding], dim=0)
            paths_pos_l_padded.append(path_pos)

        # Stack into batch: [n_agents, H, pos_dim]
        paths_pos_b = torch.stack(paths_pos_l_padded)
        # Permute to [H, n_agents, pos_dim]
        paths_pos_b = paths_pos_b.permute(1, 0, 2)

        # Check collisions
        collisions_pairwise_b, collision_points_b = self.reference_robot.check_rr_collisions(paths_pos_b)

        # Find collision indices
        collision_indices = torch.nonzero(collisions_pairwise_b.int())

        for collision_index in collision_indices:
            t, agent_id_a, agent_id_b = collision_index
            t = int(t.item())
            agent_id_a = int(agent_id_a.item())
            agent_id_b = int(agent_id_b.item())

            # Get full state (handle out of bounds)
            t_a = min(t, len(paths[agent_id_a]) - 1)
            t_b = min(t, len(paths[agent_id_b]) - 1)

            # Create point conflict
            conflicts.append(
                PointConflict(
                    agent_ids=[agent_id_a, agent_id_b],
                    q_l=[
                        paths[agent_id_a][t_a],  # Full state
                        paths[agent_id_b][t_b]
                    ],
                    p_l=[
                        paths_pos_l_padded[agent_id_a][t],  # Position only
                        paths_pos_l_padded[agent_id_b][t]
                    ],
                    t_from=t,
                    t_to=t
                )
            )

        return conflicts

    def _create_constraint_from_conflict(self, conflict: Conflict, agent_id: int) -> Constraint:
        """
        Create a constraint from a conflict for a specific agent.

        Args:
            conflict: Detected conflict
            agent_id: Agent to constrain

        Returns:
            Constraint object
        """
        # Use MultiPointConstraint to avoid conflict region
        # PointConflict stores positions in agent_id_to_p dict
        conflict_point = conflict.agent_id_to_p[agent_id]
        conflict_state = conflict.agent_id_to_q[agent_id]

        # Create constraint: avoid this point at this timestep
        # MultiPointConstraint takes t_range_l (list of tuples), q_l, radius_l
        constraint = MultiPointConstraint(
            q_l=[conflict_state],
            t_range_l=[(conflict.t_from, conflict.t_to)],  # Time range tuple
            radius_l=[self.reference_robot.radius * 2.0]  # Safety margin
        )

        return constraint

    def _compute_step_cost(self, paths: List[torch.Tensor]) -> float:
        """
        Compute cost of taking one step from current configuration.

        Args:
            paths: List of path tensors

        Returns:
            Total cost (sum of distances)
        """
        total_cost = 0.0
        for path in paths:
            if len(path) >= 2:
                step_dist = torch.norm(path[1, :2] - path[0, :2])
                total_cost += step_dist.item()
        return total_cost

    def _reconstruct_paths(self, goal_config: Configuration) -> List[torch.Tensor]:
        """
        Reconstruct full paths from goal configuration by backtracking.

        Args:
            goal_config: Final configuration

        Returns:
            List of full trajectories, one per agent
        """
        # Backtrack through configurations
        configs = []
        current = goal_config
        while current is not None:
            configs.append(current)
            current = current.parent

        configs.reverse()

        # Extract positions for each agent over time
        paths = []
        for agent_id in range(self.num_agents):
            positions = [config.positions[agent_id] for config in configs]
            # Stack into trajectory: [T, pos_dim]
            trajectory = torch.stack(positions)
            paths.append(trajectory)

        return paths

    def render_paths(self, paths_l, visualize_dir, **kwargs):
        """
        Render agent paths for visualization.

        Args:
            paths_l: List of agent trajectories
            visualize_dir: Directory to save visualization
        """
        fig, ax = create_fig_and_axes(self.reference_task.env)

        for i, path in enumerate(paths_l):
            if isinstance(path, torch.Tensor):
                positions = path[:, :2].cpu().numpy()
            else:
                positions = path[:, :2]

            color = self.agent_color_l[i]
            ax.plot(positions[:, 0], positions[:, 1],
                   color=color, linewidth=2, alpha=0.7, label=f'Agent {i}')

            # Mark start and goal
            ax.scatter(positions[0, 0], positions[0, 1],
                      color=color, marker='o', s=100, edgecolors='black', zorder=10)
            ax.scatter(positions[-1, 0], positions[-1, 1],
                      color=color, marker='*', s=200, edgecolors='black', zorder=10)

        ax.legend()
        ax.set_title(f'LaCAM: {self.num_agents} agents')

        # Save figure
        save_path = Path(visualize_dir) / 'lacam_trajectories.png'
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        print(f"{GREEN}Visualization saved to: {save_path}{RESET}")
