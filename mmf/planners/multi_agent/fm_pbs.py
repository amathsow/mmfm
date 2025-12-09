"""
FM-PBS: Flow Matching with Priority-Based Search

Efficient implementation using:
- SearchState from CBS (stores batch of paths)
- Incremental replanning (only replan affected agents)
- Soft constraints from other agents' paths (like PP)
"""

import os
import time
import torch
import heapq
import matplotlib.pyplot as plt
from copy import deepcopy
from typing import List, Set, Tuple, Optional, Dict
from collections import defaultdict

from mmf.common.experiments import TrialSuccessStatus
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer, create_fig_and_axes
from mmf.common.constraints import MultiPointConstraint
from mmf.common.conflicts import VertexConflict, Conflict
from mmf.common import densify_trajs, is_multi_agent_start_goal_states_valid, global_pad_paths
from mmf.config.mmf_params import MMFParams as params
from mmf.planners.multi_agent.cbs import SearchState

CYAN = '\033[96m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
RED = '\033[91m'
RESET = '\033[0m'


class PBSNode:
    """A node in the Priority-Based Search tree."""
    
    def __init__(self, priorities: Set[Tuple[int, int]], parent=None):
        self.priorities = priorities  # Set of (high_priority_agent, low_priority_agent)
        self.parent = parent
        self.state: Optional[SearchState] = None  # Will hold paths
        self.conflicts: List[Tuple[int, int]] = []
        self.cost = float('inf')
    
    def __lt__(self, other):
        # Prioritize by number of conflicts, then cost
        if len(self.conflicts) != len(other.conflicts):
            return len(self.conflicts) < len(other.conflicts)
        return self.cost < other.cost


class FMPBS:
    """
    FM-PBS Planner: Efficient Priority-Based Search.
    
    Uses SearchState from CBS for efficient path management.
    Only replans agents affected by new priority constraints.
    """
    
    def __init__(self, low_level_planner_l, start_l, goal_l, start_time_l=None,
                 reference_robot=None, reference_task=None, **kwargs):
        self.low_level_planner_l = low_level_planner_l
        self.num_agents = len(start_l)
        self.start_state_pos_l = start_l
        self.goal_state_pos_l = goal_l
        self.device = start_l[0].device
        self.tensor_args = low_level_planner_l[0].tensor_args
        self.results_dir = low_level_planner_l[0].results_dir
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))
        
        if start_time_l is None:
            self.start_time_l = [0] * self.num_agents
        else:
            self.start_time_l = start_time_l
        
        # References
        self.reference_robot = reference_robot if reference_robot else low_level_planner_l[0].robot
        self.reference_task = reference_task if reference_task else low_level_planner_l[0].task

        if not is_multi_agent_start_goal_states_valid(self.reference_robot, self.reference_task,
                                                      self.start_state_pos_l, self.goal_state_pos_l):
            raise ValueError('Start or goal states are invalid.')

        print(f"{CYAN}FM-PBS (Efficient) | Agents: {self.num_agents}{RESET}")

    def plan(self, runtime_limit: float = 60.0, **kwargs):
        """Main PBS planning loop with efficient incremental replanning."""
        t0 = time.time()
        
        # Priority Queue
        open_list = []
        
        # Root Node: Plan all agents sequentially (like PP)
        root = PBSNode(set())
        self._plan_root_node(root, **kwargs)
        
        if not root.conflicts:
            elapsed = time.time() - t0
            best_paths = self._extract_paths(root.state)
            print(f"{GREEN}FM-PBS: Solution at root! Time: {elapsed:.2f}s{RESET}")
            return best_paths, 0, TrialSuccessStatus.SUCCESS, 0
        
        heapq.heappush(open_list, root)
        nodes_expanded = 0
        
        while open_list and (time.time() - t0 < runtime_limit):
            curr = heapq.heappop(open_list)
            nodes_expanded += 1
            
            if not curr.conflicts:
                elapsed = time.time() - t0
                best_paths = self._extract_paths(curr.state)
                print(f"{GREEN}FM-PBS: Solution! Nodes: {nodes_expanded} | Time: {elapsed:.2f}s{RESET}")
                return best_paths, nodes_expanded, TrialSuccessStatus.SUCCESS, 0
            
            # Branch on first conflict
            a1, a2 = curr.conflicts[0]
            
            # Branch A: a1 > a2 (a1 plans first)
            child_a = self._create_child(curr, a1, a2, **kwargs)
            if child_a:
                heapq.heappush(open_list, child_a)
            
            # Branch B: a2 > a1
            child_b = self._create_child(curr, a2, a1, **kwargs)
            if child_b:
                heapq.heappush(open_list, child_b)
            
            if nodes_expanded % 5 == 0:
                print(f"  PBS: {nodes_expanded} nodes, best has {len(curr.conflicts)} conflicts")
        
        # Return best found
        elapsed = time.time() - t0
        best = min([root] + list(open_list), key=lambda n: len(n.conflicts))
        best_paths = self._extract_paths(best.state)
        n_coll = len(best.conflicts)
        status = TrialSuccessStatus.SUCCESS if n_coll == 0 else TrialSuccessStatus.FAIL_COLLISION_AGENTS
        print(f"{YELLOW}FM-PBS: Timeout. Nodes: {nodes_expanded} | Collisions: {n_coll}{RESET}")
        return best_paths, nodes_expanded, status, n_coll

    def _plan_root_node(self, node: PBSNode, **kwargs):
        """Plan root node like PP - sequential planning with soft constraints."""
        # Pre-allocate lists with None so we can index by agent_id
        state = SearchState(
            path_bl=[None] * self.num_agents,
            ix_best_path_in_batch_l=[None] * self.num_agents
        )
        
        # Get planning order (shortest path first)
        order = self._get_planning_order(node.priorities)
        self.planned_agents = set()  # Track which agents have been planned
        
        for agent_id in order:
            # Create soft constraints from already-planned agents
            constraints = self._create_soft_constraints(state, agent_id)
            
            # Plan
            out = self.low_level_planner_l[agent_id](
                self.start_state_pos_l[agent_id],
                self.goal_state_pos_l[agent_id],
                constraints_l=constraints,
                **kwargs
            )
            
            # Store batch at agent_id index (not append!)
            state.path_bl[agent_id] = out.trajs_final
            state.ix_best_path_in_batch_l[agent_id] = out.idx_best_traj if out.idx_best_traj is not None else 0
            self.planned_agents.add(agent_id)
            
            # Try to find path with fewer conflicts
            self._select_best_from_batch(state, agent_id, out)
        
        node.state = state
        node.conflicts = self._find_collision_pairs(state)
        node.cost = self._compute_cost(state)

    def _create_child(self, parent: PBSNode, high: int, low: int, **kwargs) -> Optional[PBSNode]:
        """Create child node, only replanning the LOW priority agent."""
        # Check for contradiction
        if (low, high) in parent.priorities:
            return None
        
        new_priorities = parent.priorities.copy()
        new_priorities.add((high, low))
        
        # Check for cycles
        if not self._is_valid_ordering(new_priorities):
            return None
        
        child = PBSNode(new_priorities, parent)
        
        # EFFICIENT: Copy parent's state, only replan LOW agent
        child.state = parent.state.get_copy()
        
        # Replan the LOW priority agent with constraint from HIGH agent's path
        self._replan_agent(child, low, **kwargs)
        
        child.conflicts = self._find_collision_pairs(child.state)
        child.cost = self._compute_cost(child.state)
        
        return child

    def _replan_agent(self, node: PBSNode, agent_id: int, **kwargs):
        """Replan a single agent with current constraints."""
        # Create soft constraints from ALL other agents
        constraints = self._create_soft_constraints(node.state, agent_id)
        
        # Make constraints HARD for agents that have higher priority
        for (high, low) in node.priorities:
            if low == agent_id:
                # high has priority over this agent - make those constraints hard
                for c in constraints:
                    c.is_soft = False
        
        # Plan
        out = self.low_level_planner_l[agent_id](
            self.start_state_pos_l[agent_id],
            self.goal_state_pos_l[agent_id],
            constraints_l=constraints,
            **kwargs
        )
        
        # Update state
        node.state.path_bl[agent_id] = out.trajs_final
        node.state.ix_best_path_in_batch_l[agent_id] = out.idx_best_traj if out.idx_best_traj is not None else 0
        
        # Select best from batch
        self._select_best_from_batch(node.state, agent_id, out)

    def _select_best_from_batch(self, state: SearchState, agent_id: int, out):
        """Select path from batch that minimizes conflicts."""
        if out.trajs_final_free_idxs is None or len(out.trajs_final_free_idxs) == 0:
            return
        
        best_conflicts = len(self._find_collision_pairs(state))
        best_idx = state.ix_best_path_in_batch_l[agent_id]
        
        for idx in out.trajs_final_free_idxs[:10]:  # Check top 10 candidates
            state.ix_best_path_in_batch_l[agent_id] = idx
            conflicts = len(self._find_collision_pairs(state))
            if conflicts < best_conflicts:
                best_conflicts = conflicts
                best_idx = idx
        
        state.ix_best_path_in_batch_l[agent_id] = best_idx

    def _create_soft_constraints(self, state: SearchState, agent_id: int) -> List[MultiPointConstraint]:
        """Create soft constraints from other agents' paths (like PP)."""
        if len(state.path_bl) == 0:
            return []
        
        q_l = []
        t_range_l = []
        radius_l = []
        
        for other_id in range(len(state.path_bl)):
            if other_id == agent_id:
                continue
            # Skip agents that haven't been planned yet
            if state.path_bl[other_id] is None:
                continue
            
            best_idx = state.ix_best_path_in_batch_l[other_id]
            path = state.path_bl[other_id][best_idx].squeeze(0)
            path_pos = self.reference_robot.get_position(path)
            
            for t in range(0, len(path), 2):  # Sample every 2 timesteps
                q_l.append(path_pos[t])
                t_range_l.append((t, t + 1))
                radius_l.append(params.vertex_constraint_radius)
        
        if not q_l:
            return []
        
        constraint = MultiPointConstraint(q_l=q_l, t_range_l=t_range_l)
        constraint.radius_l = radius_l
        constraint.is_soft = True
        return [constraint]

    def _find_collision_pairs(self, state: SearchState) -> List[Tuple[int, int]]:
        """Find collision pairs efficiently."""
        # Count non-None paths
        valid_agents = [i for i in range(len(state.path_bl)) if state.path_bl[i] is not None]
        if len(valid_agents) < 2:
            return []
        
        # Extract best paths (keeping agent_id mapping)
        paths = []
        agent_ids = []
        for i in valid_agents:
            best_idx = state.ix_best_path_in_batch_l[i]
            path = state.path_bl[i][best_idx].squeeze(0)
            paths.append(self.reference_robot.get_position(path))
            agent_ids.append(i)
        
        # Pad paths (use 0 start time for all since we're using valid_agents subset)
        paths = global_pad_paths(paths, [0] * len(paths))
        
        # Check collisions
        collisions = []
        paths_dense = densify_trajs(paths, 1)
        
        for t in range(len(paths_dense[0])):
            positions = torch.stack([p[t] for p in paths_dense])
            coll, _ = self.reference_robot.check_rr_collisions(positions)
            
            if torch.any(coll):
                for i in range(len(paths)):
                    for j in range(i + 1, len(paths)):
                        # Use agent_ids to get actual agent IDs
                        ai, aj = agent_ids[i], agent_ids[j]
                        if coll[..., i, j] and (ai, aj) not in collisions:
                            collisions.append((ai, aj))
        
        return collisions

    def _get_planning_order(self, priorities: Set[Tuple[int, int]]) -> List[int]:
        """Topological sort with shortest-path tie-breaking."""
        adj = defaultdict(list)
        in_degree = {i: 0 for i in range(self.num_agents)}
        
        for (high, low) in priorities:
            adj[high].append(low)
            in_degree[low] += 1
        
        # Distance to goal for tie-breaking
        dists = [torch.norm(self.start_state_pos_l[i][:2] - self.goal_state_pos_l[i][:2]).item()
                 for i in range(self.num_agents)]
        
        queue = [(dists[i], i) for i in range(self.num_agents) if in_degree[i] == 0]
        heapq.heapify(queue)
        
        order = []
        while queue:
            _, u = heapq.heappop(queue)
            order.append(u)
            for v in adj[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    heapq.heappush(queue, (dists[v], v))
        
        return order

    def _is_valid_ordering(self, priorities: Set[Tuple[int, int]]) -> bool:
        """Check for cycles."""
        adj = defaultdict(list)
        in_degree = {i: 0 for i in range(self.num_agents)}
        
        for (high, low) in priorities:
            adj[high].append(low)
            in_degree[low] += 1
        
        queue = [i for i in range(self.num_agents) if in_degree[i] == 0]
        count = 0
        
        while queue:
            u = queue.pop(0)
            count += 1
            for v in adj[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    queue.append(v)
        
        return count == self.num_agents

    def _compute_cost(self, state: SearchState) -> float:
        """Compute total path cost."""
        cost = 0
        for i in range(len(state.path_bl)):
            if state.path_bl[i] is None:
                continue
            best_idx = state.ix_best_path_in_batch_l[i]
            path = state.path_bl[i][best_idx].squeeze(0)
            cost += torch.norm(path[1:, :2] - path[:-1, :2], dim=-1).sum().item()
        return cost

    def _extract_paths(self, state: SearchState) -> List[torch.Tensor]:
        """Extract best paths from state (in agent_id order)."""
        paths = []
        for i in range(len(state.path_bl)):
            if state.path_bl[i] is None:
                raise RuntimeError(f"Agent {i} has no path!")
            best_idx = state.ix_best_path_in_batch_l[i]
            path = state.path_bl[i][best_idx].squeeze(0)
            paths.append(path)
        return global_pad_paths(paths, self.start_time_l)

    def render_paths(self, paths_l: List[torch.Tensor], constraints_l=None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None,
                     plot_trajs=True, show_robot_in_image=True):
        """Render trajectories."""
        planner_visualizer = PlanningVisualizer(task=self.reference_task)
        paths_l = [path.unsqueeze(0) for path in paths_l]

        if animation_duration is None or animation_duration == 0:
            fig, ax = create_fig_and_axes()
            for agent_id in range(self.num_agents):
                planner_visualizer.render_robot_trajectories(
                    fig=fig, ax=ax, trajs=paths_l[agent_id],
                    start_state=self.start_state_pos_l[agent_id],
                    goal_state=self.goal_state_pos_l[agent_id],
                    colors=[self.agent_color_l[agent_id]],
                    show_robot_in_image=show_robot_in_image
                )
            # Ensure output is .png for static image
            output_fpath = output_fpath or os.path.join(self.results_dir, 'fm-pbs.png')
            if output_fpath.endswith('.gif'):
                output_fpath = output_fpath.replace('.gif', '.png')
            if not output_fpath.endswith('.png'):
                output_fpath += '.png'
            print(f'Saving static image to: {output_fpath}')
            plt.axis('off')
            plt.savefig(output_fpath, dpi=100, bbox_inches='tight')
            return

        # For animation
        output_fpath = output_fpath or os.path.join(self.results_dir, 'fm-pbs.gif')
        print(f'Rendering animation to: {output_fpath}')
        planner_visualizer.animate_multi_robot_trajectories(
            trajs_l=paths_l,
            start_state_l=self.start_state_pos_l,
            goal_state_l=self.goal_state_pos_l,
            plot_trajs=plot_trajs,
            video_filepath=output_fpath,
            n_frames=max((2, paths_l[0].shape[1])) if n_frames is None else n_frames,
            anim_time=animation_duration,
            colors=self.agent_color_l
        )
