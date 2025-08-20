"""
MIT License

Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
# Standard imports
import os
import time
from pathlib import Path
from typing import List
import random  # NEW: used for rollout sampling randomness
import heapq  # NEW: for A* priority queue
from dataclasses import dataclass
from typing import Optional

import matplotlib.pyplot as plt
import torch

from mmd.common.experiments import TrialSuccessStatus
from mmd.common.pretty_print import *
from mmd.common import global_pad_paths, densify_trajs, is_multi_agent_start_goal_states_valid
from mmd.common.constraints import MultiPointConstraint
from mmd.common.conflicts import Conflict
from mmd.config import MMDParams as params
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer, create_fig_and_axes


class PIBT:
    """
    Priority Inheritance with Backtracking (PIBT) style planner adapted to continuous trajectories.

    This implementation follows the spirit of PIBT by:
    - precomputing each agent's candidate trajectory independently
    - resolving per-timestep conflicts by a priority ordering with inheritance
    - allowing wait moves when conflicts cannot be resolved locally

    Reference inspiration: `pypibt` (MIT) [Kei18/pypibt].
    """

    @dataclass
    class SearchNode:
        """Node in the A* search tree for each agent"""
        pos: torch.Tensor
        timestep: int
        g_cost: float  # Cost from start
        h_cost: float  # Heuristic cost to goal
        parent: Optional['PIBT.SearchNode'] = None
        
        @property
        def f_cost(self) -> float:
            return self.g_cost + self.h_cost
        
        def __lt__(self, other):
            return self.f_cost < other.f_cost

    def __init__(self, low_level_planner_l,
                 start_l: List[torch.Tensor],
                 goal_l: List[torch.Tensor],
                 start_time_l: List[int] = None,
                 reference_robot=None,
                 reference_task=None,
                 **kwargs):
        
        self.low_level_planner_l = low_level_planner_l
        self.debug = kwargs.get('debug', False)  # Changed to False by default
        
        # Detect if using OT flow matching
        self.is_ot_flow = False
        if hasattr(low_level_planner_l[0], 'is_ot_model'):
            self.is_ot_flow = low_level_planner_l[0].is_ot_model
            if self.is_ot_flow:
                print(CYAN + 'PIBT detected OT Flow Matching - using optimized parameters' + RESET)
        
        self.num_agents = len(start_l)
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))
        self.start_state_pos_l = start_l
        self.goal_state_pos_l = goal_l
        
        if start_time_l is None:
            self.start_time_l = [0] * self.num_agents
        else:
            self.start_time_l = start_time_l
            
        # Keep a reference robot for collision checking
        if reference_robot is None:
            print(CYAN + 'Using the first robot in the low level planner list as the reference robot.' + RESET)
            self.reference_robot = self.low_level_planner_l[0].robot
        else:
            self.reference_robot = reference_robot
            
        if reference_task is None:
            print(CYAN + 'Using the first task in the low level planner list as the reference task.' + RESET)
            self.reference_task = self.low_level_planner_l[0].task
        else:
            self.reference_task = reference_task
            
        self.tensor_args = self.low_level_planner_l[0].tensor_args
        self.results_dir = self.low_level_planner_l[0].results_dir
        
        # Check for collisions in start and goal states
        if not is_multi_agent_start_goal_states_valid(self.reference_robot,
                                                      self.reference_task,
                                                      self.start_state_pos_l,
                                                      self.goal_state_pos_l):
            raise ValueError('Start or goal states are invalid.')

    def render_paths(self, paths_l: List[torch.Tensor], constraints_l: List[MultiPointConstraint] = None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None, plot_trajs=True,
                     show_robot_in_image=True):
        planner_visualizer = PlanningVisualizer(task=self.reference_task)
        # Add batch dimension to all paths.
        paths_l = [path.unsqueeze(0) for path in paths_l]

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
                    show_robot_in_image=show_robot_in_image
                )
            if output_fpath is None:
                output_fpath = os.path.join(self.results_dir, 'robot-traj.png')
            if not output_fpath.endswith('.png'):
                output_fpath = output_fpath + '.png'
            print(f'Saving image to: file://{os.path.abspath(output_fpath)}')
            plt.axis('off')
            plt.savefig(output_fpath, dpi=100, bbox_inches='tight', pad_inches=0)
            return

        base_file_name = Path(os.path.basename(__file__)).stem
        if output_fpath is None:
            output_fpath = os.path.join(self.results_dir, f'{base_file_name}-robot-traj.gif')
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

    def _check_continuous_collision(self, pos1_start: torch.Tensor, pos1_end: torch.Tensor,
                                   pos2_start: torch.Tensor, pos2_end: torch.Tensor) -> tuple:
        """
        Check if two spherical agents moving from start to end positions will collide.
        Uses exact geometric calculation for sphere-sphere collision.
        Returns: (will_collide, minimum_distance)
        """
        # Agent positions and velocities
        p_a = pos1_start
        v_a = pos1_end - pos1_start  # Movement vector for this timestep
        
        p_b = pos2_start  
        v_b = pos2_end - pos2_start  # Movement vector for this timestep
        
        # Relative motion
        p_rel = p_a - p_b
        v_rel = v_a - v_b
        
        # Robot parameters - spherical agents
        radius = getattr(self.reference_robot, 'radius', 0.05)
        safety_margin = 1.2  # 20% safety margin
        R = 2 * radius * safety_margin  # Combined radius for collision with safety margin
        R2 = R * R
        
        # Check if already colliding
        dist2_initial = torch.dot(p_rel, p_rel)
        initial_dist = torch.sqrt(dist2_initial).item()
        
        if dist2_initial <= R2:
            return True, initial_dist
        
        # Check if there's relative motion
        v_rel_mag2 = torch.dot(v_rel, v_rel)
        if v_rel_mag2 < 1e-10:
            # No relative motion - check if they're close
            return initial_dist < R, initial_dist
        
        # Quadratic equation: ||p_rel + t*v_rel||^2 = R^2
        # Expanding: (p_rel + t*v_rel)·(p_rel + t*v_rel) = R^2
        # a*t^2 + b*t + c = 0, where c = ||p_rel||^2 - R^2
        
        a = v_rel_mag2
        b = 2.0 * torch.dot(p_rel, v_rel)
        c = dist2_initial - R2
        
        # Check if moving apart (b >= 0 means dot product is positive)
        if b >= 0:
            # Agents moving apart or parallel - no collision
            return False, initial_dist
        
        # Calculate discriminant
        discriminant = b*b - 4*a*c
        
        if discriminant < 0:
            # No real roots - no collision
            # Find closest approach
            t_closest = -b / (2*a)
            t_closest = torch.clamp(t_closest, 0, 1)
            p_closest = p_rel + t_closest * v_rel
            min_dist = torch.norm(p_closest).item()
            return False, min_dist
        
        # Calculate time to collision (first intersection)
        sqrt_disc = torch.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2*a)  # First collision time
        t2 = (-b + sqrt_disc) / (2*a)  # Exit collision time
        
        # Check if collision happens within this timestep [0, 1)
        # Use stricter bounds for safety
        collision_threshold = 0.95  # Collision before 95% of timestep
        if t1 <= collision_threshold and t2 >= 0.0:
            # Collision occurs during this timestep
            t_impact = torch.clamp(t1, 0, collision_threshold)
            p_impact = p_rel + t_impact * v_rel
            impact_dist = torch.norm(p_impact).item()
            return True, impact_dist
        
        # No collision in this timestep, find minimum distance
        t_closest = torch.clamp(-b / (2*a), 0, 1)
        p_closest = p_rel + t_closest * v_rel
        min_dist = torch.norm(p_closest).item()
        return False, min_dist

    def plan(self, runtime_limit=1000):
        """
        PIBT-style planning with FlowMatching trajectories and exact collision detection.
        """
        start_time = time.time()
        success_status = TrialSuccessStatus.UNKNOWN

        print("Flow-Informed PIBT: Starting continuous multi-agent planning")
        
        # Get robot radius
        radius = getattr(self.reference_robot, 'radius', 0.1)
        print(f"Robot radius: {radius}, collision distance: {2 * radius}")
        
        # Pre-compute ideal flow trajectories for all agents
        print("Pre-computing flow trajectories for all agents...")
        ideal_trajectories = []
        
        for i in range(self.num_agents):
            planner = self.low_level_planner_l[i]
            start_state = torch.cat([self.start_state_pos_l[i], torch.zeros(2, **self.tensor_args)])
            goal_state = torch.cat([self.goal_state_pos_l[i], torch.zeros(2, **self.tensor_args)])
            
            # Get flow trajectory
            planner_output = planner(
                start_state_pos=start_state,
                goal_state_pos=goal_state,
                n_samples=1,
                use_guidance=False  # Pure flow for ideal trajectories
            )
            
            if planner_output and planner_output.trajs_final is not None:
                traj = planner_output.trajs_final[0]
                ideal_trajectories.append(traj)
                print(f"  Agent {i}: Got flow trajectory with final distance to goal: {torch.norm(traj[-1, :2] - self.goal_state_pos_l[i]).item():.3f}")
            else:
                # Straight line fallback
                H = 64
                traj = torch.zeros((H, 4), **self.tensor_args)
                for t in range(H):
                    alpha = t / (H - 1)
                    traj[t, :2] = (1 - alpha) * self.start_state_pos_l[i] + alpha * self.goal_state_pos_l[i]
                ideal_trajectories.append(traj)
                print(f"  Agent {i}: Using straight line")
        
        H = len(ideal_trajectories[0])
        self.ideal_trajectories = ideal_trajectories  # Store for A* search
        
        # ------------------------------------------------------------
        # NEW: MMF rollout sampling (K rollouts, keep top-M snippets)
        # ------------------------------------------------------------
        self.snippet_rollouts_l = []  # Per-agent list of top-M snippets
        K = 32  # number of rollouts
        H_quarter = max(8, H // 4)  # Longer snippets for better guidance
        M = 3  # Fewer but higher quality snippets
        
        print("Sampling MMF rollouts for guidance...")
        for agent_id in range(self.num_agents):
            snippets = self._sample_mmf_rollouts(agent_id, K=K, horizon=H_quarter, keep_top_M=M)
            self.snippet_rollouts_l.append(snippets)
            print(f"  Agent {agent_id}: sampled {len(snippets)} snippets of length {H_quarter}")
        
        # ------------------------------------------------------------
        # NEW: A* search tree planning with anytime improvement
        # ------------------------------------------------------------
        return self._plan_with_astar_trees(H, runtime_limit, start_time)
    
    def _plan_with_astar_trees(self, H: int, runtime_limit: float, start_time: float):
        """Main planning loop using A* search trees for each agent"""
        success_status = TrialSuccessStatus.UNKNOWN
        
        # Hyperparameters - adjusted for better MMF utilization
        w1, w2 = 1.0, 2.0  # Increased flow weight
        max_iterations = 3  # Fewer iterations but better quality
        hotspot_threshold = 0.5 * (2 * getattr(self.reference_robot, 'radius', 0.1))
        
        best_paths = None
        best_conflicts = float('inf')
        best_adherence = 0.0
        
        for iteration in range(max_iterations):
            if time.time() - start_time > runtime_limit:
                break
                
            print(f"\nA* Planning Iteration {iteration + 1}")
            
            # Plan paths using A* search trees
            planned_paths = self._plan_paths_astar(H, w1, w2)
            
            if planned_paths is None:
                print("No valid solution found")
                break
            
            # Check conflicts and adherence
            conflicts = self._get_conflicts_from_paths(planned_paths)
            num_conflicts = len(conflicts)
            
            # Calculate data adherence (how well paths follow ideal trajectories)
            adherence = self._calculate_data_adherence(planned_paths)
            
            print(f"Iteration {iteration + 1}: {num_conflicts} conflicts, adherence: {adherence:.3f}")
            
            # Update best solution based on both conflicts and adherence
            solution_score = num_conflicts * 10 + (1.0 - adherence) * 5  # Combined score
            best_score = best_conflicts * 10 + (1.0 - best_adherence) * 5
            
            if solution_score < best_score:
                best_conflicts = num_conflicts
                best_adherence = adherence
                best_paths = [path.clone() for path in planned_paths]
                print(f"New best solution: conflicts={num_conflicts}, adherence={adherence:.3f}")
            
            # Termination conditions
            if num_conflicts == 0 and adherence > 0.7:
                print("High-quality collision-free solution found!")
                break
            
            if iteration == 0:
                initial_conflicts = num_conflicts
            elif iteration > 0 and abs(num_conflicts - best_conflicts) < 0.1 * max(1, initial_conflicts):
                print("Improvement plateaued, stopping")
                break
            
            # Adjust weights for next iteration
            if adherence < 0.5:
                w2 *= 1.5  # Increase flow weight if adherence is low
                print(f"Low adherence, increasing flow weight to {w2:.1f}")
        
        if best_paths is None:
            # Fallback to original method
            print("A* search failed, falling back to original PIBT")
            return self._plan_original_pibt(H)
        
        # Final collision count
        final_conflicts = self._count_collision_timesteps(best_paths)
        final_adherence = self._calculate_data_adherence(best_paths)
        print(f"Final solution: {final_conflicts} collision timesteps, adherence: {final_adherence:.3f}")
        
        success_status = TrialSuccessStatus.SUCCESS if final_conflicts == 0 else TrialSuccessStatus.FAIL_COLLISION_AGENTS
        return best_paths, 0, success_status, final_conflicts
    
    def _plan_paths_astar(self, H: int, w1: float, w2: float) -> List[torch.Tensor]:
        """Plan paths for all agents using A* search trees with priority ordering"""
        planned_paths = [None] * self.num_agents
        
        # Compute initial priorities based on distance to goal
        priorities = []
        for i in range(self.num_agents):
            dist = torch.norm(self.goal_state_pos_l[i] - self.start_state_pos_l[i]).item()
            priorities.append((dist + i * 0.001, i))  # Tiebreaker
        priorities.sort()
        
        print(f"Agent priorities: {[(f'{p:.3f}', i) for p, i in priorities]}")
        
        # Plan each agent in priority order
        for _, agent_id in priorities:
            path = self._astar_search_for_agent(agent_id, H, w1, w2, planned_paths)
            if path is None:
                print(f"Failed to find path for agent {agent_id}")
                return None
            planned_paths[agent_id] = path
            print(f"Agent {agent_id}: Found path with {torch.norm(path[-1, :2] - self.goal_state_pos_l[agent_id]).item():.3f} final distance to goal")
            
        return planned_paths
    
    def _astar_search_for_agent(self, agent_id: int, H: int, w1: float, w2: float, 
                                higher_priority_paths: List[torch.Tensor]) -> torch.Tensor:
        """A* search for a single agent with flow matching guidance"""
        start_pos = self.start_state_pos_l[agent_id]
        goal_pos = self.goal_state_pos_l[agent_id]
        
        # Initialize search
        start_node = self.SearchNode(
            pos=start_pos.clone(),
            timestep=0,
            g_cost=0.0,
            h_cost=self._heuristic(start_pos, goal_pos, 0.0, agent_id, w1, w2)
        )
        
        open_list = [start_node]
        closed_set = set()
        visited = {}
        
        max_expansions = 4000  # Increased for better search
        expansions = 0
        best_goal_node = None
        best_goal_dist = float('inf')
        
        while open_list and expansions < max_expansions:
            current = heapq.heappop(open_list)
            expansions += 1
            
            # Track best node
            dist_to_goal = torch.norm(current.pos - goal_pos).item()
            if dist_to_goal < best_goal_dist:
                best_goal_dist = dist_to_goal
                best_goal_node = current
            
            # Goal check
            if current.timestep >= H - 1:
                if dist_to_goal < 0.1:
                    return self._reconstruct_path(current, H)
                elif best_goal_node is not None:
                    return self._reconstruct_path(best_goal_node, H)
            
            if dist_to_goal < 0.05:
                return self._reconstruct_path(current, H)
            
            # Skip if processed
            state_key = (self._pos_to_key(current.pos), current.timestep)
            if state_key in closed_set:
                continue
            closed_set.add(state_key)
            
            # Generate successors with flow guidance
            successors = self._generate_astar_successors(current, agent_id, H)
            
            for next_pos in successors:
                next_timestep = current.timestep + 1
                if next_timestep >= H:
                    continue
                
                # Check collision with higher priority paths
                if self._collides_with_planned_paths(agent_id, current.pos, next_pos, 
                                                   next_timestep, higher_priority_paths):
                    continue
                
                # Calculate costs with flow guidance bonus
                movement = torch.norm(next_pos - current.pos).item()
                
                # Heavy penalty for waiting
                if movement < 0.01:
                    wait_penalty = 10.0
                else:
                    wait_penalty = 0.0
                
                # Progress reward
                current_goal_dist = torch.norm(current.pos - goal_pos).item()
                next_goal_dist = torch.norm(next_pos - goal_pos).item()
                progress_reward = max(0, current_goal_dist - next_goal_dist) * 3.0
                
                # Flow alignment bonus
                flow_bonus = self._calculate_flow_alignment_bonus(agent_id, current.pos, next_pos, next_timestep)
                
                g_cost = current.g_cost + movement + wait_penalty - progress_reward - flow_bonus
                h_cost = self._heuristic(next_pos, goal_pos, next_timestep / H, agent_id, w1, w2)
                
                successor = self.SearchNode(
                    pos=next_pos,
                    timestep=next_timestep,
                    g_cost=g_cost,
                    h_cost=h_cost,
                    parent=current
                )
                
                # Check if better path to this state
                state_key = (self._pos_to_key(next_pos), next_timestep)
                if state_key in visited:
                    if visited[state_key].f_cost <= successor.f_cost:
                        continue
                
                visited[state_key] = successor
                heapq.heappush(open_list, successor)
        
        print(f"A* search for agent {agent_id} exhausted after {expansions} expansions, best dist: {best_goal_dist:.3f}")
        
        if best_goal_node is not None:
            return self._reconstruct_path(best_goal_node, H)
        
        return None
    
    def _generate_astar_successors(self, current_node, agent_id: int, H: int) -> List[torch.Tensor]:
        """Generate successor positions for A* search using flow matching guidance"""
        candidates = []
        current_pos = current_node.pos
        timestep = current_node.timestep
        
        # G1: Primary flow-guided move (highest priority)
        flow_move = self._get_flow_guided_move(agent_id, current_pos, timestep)
        candidates.append(flow_move)
        
        # G2: Use flow matching model to generate guided alternatives
        guided_alternatives = self._get_flow_guided_alternatives(agent_id, current_pos, timestep)
        candidates.extend(guided_alternatives)
        
        # G3: Snippet moves (from pre-sampled rollouts)
        if agent_id < len(self.snippet_rollouts_l):
            for snippet in self.snippet_rollouts_l[agent_id]:
                if timestep < len(snippet):
                    candidates.append(snippet[timestep])
        
        # G4: Ideal trajectory move (if available)
        if hasattr(self, 'ideal_trajectories') and agent_id < len(self.ideal_trajectories):
            if timestep < len(self.ideal_trajectories[agent_id]):
                ideal_pos = self.ideal_trajectories[agent_id][timestep][:2]
                candidates.append(ideal_pos)
        
        # G5: Goal-directed moves with flow-informed variations
        goal_alternatives = self._get_goal_directed_alternatives(agent_id, current_pos, timestep)
        candidates.extend(goal_alternatives)
        
        # G6: Wait move (lowest priority, heavily penalized)
        candidates.append(current_pos.clone())
        
        return candidates
    
    def _heuristic(self, pos: torch.Tensor, goal: torch.Tensor, t_norm: float, 
                   agent_id: int, w1: float, w2: float) -> float:
        """Combined heuristic: distance to goal + flow misalignment"""
        dist_cost = torch.norm(goal - pos).item() * w1
        
        # Flow alignment cost (lower is better)
        flow_cost = self._flow_misalignment(pos, goal, t_norm, agent_id) * w2
        
        # Add time pressure - encourage reaching goal sooner
        time_pressure = t_norm * 0.5
        
        return dist_cost + flow_cost + time_pressure
    
    def _collides_with_planned_paths(self, agent_id: int, start_pos: torch.Tensor, 
                                   end_pos: torch.Tensor, timestep: int, 
                                   planned_paths: List[torch.Tensor]) -> bool:
        """Check if move collides with any already planned higher-priority paths"""
        for other_id, other_path in enumerate(planned_paths):
            if other_id == agent_id or other_path is None:
                continue
            
            # Get other agent's position at this timestep
            if timestep < len(other_path):
                other_pos_start = other_path[timestep-1][:2] if timestep > 0 else other_path[0][:2]
                other_pos_end = other_path[timestep][:2]
            else:
                # Other agent has reached end of path - assume staying at goal
                other_pos_start = other_pos_end = other_path[-1][:2]
            
            # Check collision using improved TTC
            will_collide, min_dist = self._check_continuous_collision(
                start_pos, end_pos, other_pos_start, other_pos_end
            )
            
            # Debug collision detection for problematic cases
            if will_collide:
                radius = getattr(self.reference_robot, 'radius', 0.05)
                print(f"    COLLISION DETECTED: Agent {agent_id} vs {other_id} at t={timestep}")
                print(f"      Agent {agent_id}: {start_pos.cpu().numpy().round(3)} -> {end_pos.cpu().numpy().round(3)}")
                print(f"      Agent {other_id}: {other_pos_start.cpu().numpy().round(3)} -> {other_pos_end.cpu().numpy().round(3)}")
                print(f"      Min distance: {min_dist:.3f}, Collision threshold: {2*radius*1.2:.3f}")
                return True
        
        return False
    
    def _reconstruct_path(self, goal_node, H: int) -> torch.Tensor:
        """Reconstruct path from A* search result"""
        # Trace back to get positions
        positions = []
        current = goal_node
        while current is not None:
            positions.append(current.pos)
            current = current.parent
        positions.reverse()
        
        # Create full trajectory with velocities
        trajectory = torch.zeros((H, 4), **self.tensor_args)
        
        for t in range(H):
            if t < len(positions):
                trajectory[t, :2] = positions[t]
                if t > 0:
                    trajectory[t, 2:] = (positions[t] - positions[t-1]) * 10
            else:
                # Extend last position
                trajectory[t, :2] = positions[-1]
        
        return trajectory
    
    def _pos_to_key(self, pos: torch.Tensor) -> tuple:
        """Convert position to hashable key for visited set"""
        return (round(pos[0].item(), 3), round(pos[1].item(), 3))
    
    def _identify_hotspots(self, conflicts: List, threshold: float) -> List:
        """Identify conflict hotspots for anytime refinement"""
        hotspots = []
        for conflict in conflicts:
            if hasattr(conflict, 'time') and hasattr(conflict, 'agent_ids'):
                hotspots.append({
                    'time': conflict.time,
                    'agents': conflict.agent_ids,
                    'severity': 1.0  # Could be based on collision distance
                })
        return hotspots
    
    def _count_collision_timesteps(self, paths: List[torch.Tensor]) -> int:
        """Count timesteps with collisions using improved collision detection"""
        if not paths:
            return 0
            
        collision_count = 0
        radius = getattr(self.reference_robot, 'radius', 0.05)
        safety_margin = 1.2
        collision_distance = 2 * radius * safety_margin
        H = max(len(path) for path in paths)
        
        print(f"Checking collisions with radius={radius:.3f}, collision_distance={collision_distance:.3f}")
        
        for t in range(H - 1):  # Check movements between timesteps
            for i in range(len(paths)):
                for j in range(i+1, len(paths)):
                    # Get positions for this timestep
                    if t < len(paths[i]):
                        pos_i_start = paths[i][t][:2]
                        pos_i_end = paths[i][t+1][:2] if t+1 < len(paths[i]) else pos_i_start
                    else:
                        pos_i_start = pos_i_end = paths[i][-1][:2]
                    
                    if t < len(paths[j]):
                        pos_j_start = paths[j][t][:2]
                        pos_j_end = paths[j][t+1][:2] if t+1 < len(paths[j]) else pos_j_start
                    else:
                        pos_j_start = pos_j_end = paths[j][-1][:2]
                    
                    # Check collision during movement
                    will_collide, min_dist = self._check_continuous_collision(
                        pos_i_start, pos_i_end, pos_j_start, pos_j_end
                    )
                    
                    if will_collide:
                        collision_count += 1
                        print(f"  Collision t={t}: agents {i},{j}, min_dist={min_dist:.3f} < {collision_distance:.3f}")
                        break  # Only count one collision per timestep
        
        return collision_count
    
    def _plan_original_pibt(self, H: int):
        """Fallback to original PIBT implementation"""
        print("Using original PIBT as fallback...")
        
        # Initialize actual trajectories
        actual_trajectories = []
        for i in range(self.num_agents):
            traj = torch.zeros((H, 4), **self.tensor_args)
            traj[0, :2] = self.start_state_pos_l[i]
            actual_trajectories.append(traj)
        
        # Use ideal trajectories if available
        if not hasattr(self, 'ideal_trajectories'):
            # Create simple straight-line trajectories
            ideal_trajectories = []
            for i in range(self.num_agents):
                traj = torch.zeros((H, 4), **self.tensor_args)
                for t in range(H):
                    alpha = t / (H - 1)
                    traj[t, :2] = (1 - alpha) * self.start_state_pos_l[i] + alpha * self.goal_state_pos_l[i]
                ideal_trajectories.append(traj)
            self.ideal_trajectories = ideal_trajectories
        
        # Original PIBT main loop
        for t in range(1, H):
            # Current positions
            current_pos = [actual_trajectories[i][t-1, :2] for i in range(self.num_agents)]
            
            # Desired next positions from ideal trajectories
            desired_pos = [self.ideal_trajectories[i][min(t, H-1), :2] for i in range(self.num_agents)]
            
            # Compute priorities
            priorities = []
            for i in range(self.num_agents):
                flow_direction = desired_pos[i] - current_pos[i]
                goal_direction = self.goal_state_pos_l[i] - current_pos[i]
                
                if torch.norm(flow_direction) > 1e-6 and torch.norm(goal_direction) > 1e-6:
                    flow_dir_norm = flow_direction / torch.norm(flow_direction)
                    goal_dir_norm = goal_direction / torch.norm(goal_direction)
                    alignment = torch.dot(flow_dir_norm, goal_dir_norm).item()
                    flow_magnitude = torch.norm(flow_direction).item()
                    priority_score = (2.0 - alignment) / (flow_magnitude + 0.1)
                    dist_to_goal = torch.norm(goal_direction).item()
                    priority_score += dist_to_goal * 0.1
                else:
                    priority_score = 0.0 if torch.norm(goal_direction) < 0.05 else 100.0
                
                priority_score += i * 0.001
                priorities.append((priority_score, i))
            
            priorities.sort()
            
            # Plan next positions using PIBT
            next_pos = [None] * self.num_agents
            pushed_agents = set()
            
            for priority_idx, (_, agent_id) in enumerate(priorities):
                direction = desired_pos[agent_id] - current_pos[agent_id]
                
                max_step = 0.15
                if torch.norm(direction) > max_step:
                    direction = direction / torch.norm(direction) * max_step
                
                candidate = current_pos[agent_id] + direction
                
                # Check collisions
                blocking_agents = []
                for other_id in range(self.num_agents):
                    if other_id == agent_id:
                        continue
                    
                    other_next = next_pos[other_id] if next_pos[other_id] is not None else current_pos[other_id]
                    
                    will_collide, _ = self._check_continuous_collision(
                        current_pos[agent_id], candidate,
                        current_pos[other_id], other_next
                    )
                    
                    if will_collide:
                        blocking_agents.append(other_id)
                
                if not blocking_agents:
                    next_pos[agent_id] = candidate
                else:
                    # Try to wait
                    next_pos[agent_id] = current_pos[agent_id]
            
            # Update actual trajectories
            for i in range(self.num_agents):
                actual_trajectories[i][t, :2] = next_pos[i]
                actual_trajectories[i][t, 2:] = (next_pos[i] - current_pos[i]) * 10
            
            # Check if all at goal
            all_at_goal = True
            for i in range(self.num_agents):
                if torch.norm(next_pos[i] - self.goal_state_pos_l[i]) > 0.05:
                    all_at_goal = False
                    break
            
            if all_at_goal:
                for tt in range(t+1, H):
                    for i in range(self.num_agents):
                        actual_trajectories[i][tt, :2] = self.goal_state_pos_l[i]
                break
        
        # Count collisions
        num_collisions = self._count_collision_timesteps(actual_trajectories)
        success_status = TrialSuccessStatus.SUCCESS if num_collisions == 0 else TrialSuccessStatus.FAIL_COLLISION_AGENTS
        
        return actual_trajectories, 0, success_status, num_collisions
    
    def _compute_flow_priorities(self, current_positions: List[torch.Tensor], timestep: int) -> List[tuple]:
        """Compute flow-informed priorities for all agents"""
        priorities = []
        
        for agent_id in range(self.num_agents):
            current_pos = current_positions[agent_id]
            goal_pos = self.goal_state_pos_l[agent_id]
            
            # Base priority: distance to goal (lower distance = higher priority)
            dist_to_goal = torch.norm(goal_pos - current_pos).item()
            
            # Flow-informed priority: use MMF vector field alignment
            flow_priority = self._get_flow_alignment_priority(agent_id, current_pos, timestep)
            
            # Combined priority (lower value = higher priority)
            combined_priority = dist_to_goal * (1.0 + flow_priority) + agent_id * 0.001  # Add small tiebreaker
            priorities.append((combined_priority, agent_id))
        
        # Sort by priority (lower value = higher priority)
        priorities.sort(key=lambda x: x[0])
        return priorities
    
    def _get_flow_alignment_priority(self, agent_id: int, current_pos: torch.Tensor, timestep: int) -> float:
        """Get flow alignment priority adjustment"""
        try:
            flow_model = getattr(self.low_level_planner_l[agent_id], 'model', None)
            if flow_model is None:
                return 0.0
            
            # Query vector field at current position
            state = torch.cat([current_pos, torch.zeros(2, **self.tensor_args)])
            x_t = state.view(1, 1, -1)
            t_flow = torch.tensor([timestep / 64.0], **self.tensor_args)  # Normalize time
            v_pred = flow_model.predict_vector_field(x_t, t_flow)[0, 0]
            v_pos = v_pred[:2]
            
            # Compute alignment with goal direction
            dir_to_goal = self.goal_state_pos_l[agent_id] - current_pos
            if torch.norm(dir_to_goal) < 1e-6:
                return 0.0  # Already at goal
            
            dir_to_goal = dir_to_goal / torch.norm(dir_to_goal)
            if torch.norm(v_pos) < 1e-6:
                return 1.0  # No flow direction, lower priority
            
            v_pos_norm = v_pos / torch.norm(v_pos)
            alignment = torch.dot(v_pos_norm, dir_to_goal).clamp(min=-1.0, max=1.0).item()
            
            # Convert alignment to priority adjustment (better alignment = lower value = higher priority)
            return (1.0 - alignment) * 0.5  # Range [0, 1]
            
        except Exception:
            return 0.5  # Default priority adjustment
    
    def _pibt_plan_move(self, agent_id: int, timestep: int, current_pos: torch.Tensor, 
                         planned_positions: List[torch.Tensor], agent_priorities: List[tuple],
                         current_positions: List[torch.Tensor]) -> torch.Tensor:
        """Plan a single move for an agent using PIBT collision resolution"""
        # Generate candidate moves, separating wait action
        all_candidates = self._generate_move_candidates(agent_id, current_pos, timestep)
        active_candidates = all_candidates[:-1]  # All moves except waiting
        wait_candidate = all_candidates[-1]
        
        if self.debug and timestep <= 3:  # Only debug first few timesteps
            print(f"\nAgent {agent_id} at timestep {timestep}:")
            print(f"  Current pos: {current_pos.tolist()}")
            print(f"  Goal pos: {self.goal_state_pos_l[agent_id].tolist()}")
            print(f"  Candidates: {[c.tolist() for c in active_candidates[:2]]}")  # Show first 2 candidates

        # Try to find a valid active move without pushing
        for i, candidate_pos in enumerate(active_candidates):
            if self._is_move_valid(agent_id, current_pos, candidate_pos, planned_positions, current_positions):
                if self.debug and timestep <= 3:
                    print(f"  ✓ Agent {agent_id} chose candidate {i}: {candidate_pos.tolist()}")
                return candidate_pos

        # If no valid active move is found, try to push other agents
        for candidate_pos in active_candidates:
            if self._try_priority_inheritance(agent_id, candidate_pos, planned_positions, agent_priorities, current_positions,
                                          timestep):
                if self.debug and timestep <= 3:
                    print(f"  ✓ Agent {agent_id} pushed others and moved to: {candidate_pos.tolist()}")
                return candidate_pos

        # If no move can be made, wait.
        if self.debug and timestep <= 3:
            print(f"  ✗ Agent {agent_id} waiting (all moves blocked)")
        return wait_candidate
 
    def _generate_move_candidates(self, agent_id: int, current_pos: torch.Tensor, timestep: int) -> List[torch.Tensor]:
        """Generate candidate moves for an agent using flow guidance"""
        candidates = []
        
        # Candidate 1: Flow-guided move
        flow_move = self._get_flow_guided_move(agent_id, current_pos, timestep)
        candidates.append(flow_move)

        # NEW Candidate 2: snippet-guided move (if available)
        snippet_move = None
        if hasattr(self, 'snippet_rollouts_l') and agent_id < len(self.snippet_rollouts_l):
            snippet = self.snippet_rollouts_l[agent_id]
            if snippet is not None and timestep < len(snippet):
                snippet_move = snippet[timestep]
                if torch.is_tensor(snippet_move):
                    candidates.append(snippet_move)

        # Add sidestep candidates for deviation (based on flow move)
        move_vec = flow_move - current_pos
        if torch.norm(move_vec) > 1e-6:
            # Calculate perpendicular vector for sidestepping
            perp_vec = torch.tensor([-move_vec[1], move_vec[0]], **self.tensor_args)
            perp_vec_norm = perp_vec / torch.norm(perp_vec)
            
            nudge_dist = 0.2  # Sidestep distance
            
            # Candidate: Sidestep Left
            candidates.append(flow_move + nudge_dist * perp_vec_norm)
            
            # Candidate: Sidestep Right
            candidates.append(flow_move - nudge_dist * perp_vec_norm)

        # Candidate: Direct move towards goal
        goal_move = self._get_goal_directed_move(agent_id, current_pos)
        candidates.append(goal_move)
        
        # Candidate: Wait (stay in current position)
        candidates.append(current_pos.clone())
        
        return candidates
    
    def _get_flow_guided_move(self, agent_id: int, current_pos: torch.Tensor, timestep: int) -> torch.Tensor:
        """Get a move guided by the MMF vector field"""
        try:
            flow_model = getattr(self.low_level_planner_l[agent_id], 'model', None)
            if flow_model is None:
                return self._get_goal_directed_move(agent_id, current_pos)
            
            # Query vector field
            state = torch.cat([current_pos, torch.zeros(2, **self.tensor_args)])
            x_t = state.view(1, 1, -1)
            t_flow = torch.tensor([timestep / 64.0], **self.tensor_args)
            v_pred = flow_model.predict_vector_field(x_t, t_flow)[0, 0]
            v_pos = v_pred[:2]
            
            # Scale movement appropriately
            max_step = 0.1  # Maximum step size
            if torch.norm(v_pos) > max_step:
                v_pos = v_pos / torch.norm(v_pos) * max_step
            
            new_pos = current_pos + v_pos
            return new_pos
            
        except Exception:
            return self._get_goal_directed_move(agent_id, current_pos)
    
    def _get_goal_directed_move(self, agent_id: int, current_pos: torch.Tensor) -> torch.Tensor:
        """Get a move directly towards the goal"""
        goal_pos = self.goal_state_pos_l[agent_id]
        direction = goal_pos - current_pos
        
        if torch.norm(direction) < 1e-6:
            return current_pos.clone()  # Already at goal
        
        # Scale to reasonable step size
        max_step = 0.1
        if torch.norm(direction) > max_step:
            direction = direction / torch.norm(direction) * max_step
        
        return current_pos + direction
 
    def _is_move_valid_against_one_agent(self, agent_id: int, agent_start_pos: torch.Tensor, agent_candidate_pos: torch.Tensor,
                                         other_id: int, planned_positions: List[torch.Tensor],
                                         current_positions: List[torch.Tensor]) -> bool:
         """Check for collision with another agent using analytical Time-to-Collision."""
         # Setup from user's explanation
         p_a = agent_start_pos
         v_a = agent_candidate_pos - agent_start_pos
 
         p_b = current_positions[other_id]
         other_planned_pos = planned_positions[other_id]
         v_b = torch.zeros_like(p_b)
         if other_planned_pos is not None:
             v_b = other_planned_pos - p_b
 
         # Relative motion
         p_rel = p_a - p_b
         v_rel = v_a - v_b
 
         # Radii
         radius = getattr(self.reference_robot, 'radius', 0.1)
         R = 2 * radius
         R2 = R**2
 
         # Quadratic equation coefficients for t: ||p_rel + v_rel*t||^2 = R^2
         a = torch.dot(v_rel, v_rel)
         b = 2 * torch.dot(p_rel, v_rel)
         c = torch.dot(p_rel, p_rel) - R2
 
         # If already colliding at t=0, move is invalid.
         if c < 0:
             if self.debug: print(f"  [COLLISION] A{agent_id} vs A{other_id}: Already colliding (c={c:.3f} < 0)")
             return False
 
         # If relative velocity is effectively zero, no new collision will occur.
         if a < 1e-6:
             return True
 
         # If agents are not moving towards each other, no collision.
         if b >= 0:
             return True
 
         # Discriminant of the quadratic equation
         disc = b**2 - 4*a*c
         if disc < 0:
             return True  # No real roots means no collision
 
         # Time of collision
         t = (-b - torch.sqrt(disc)) / (2*a)
 
         # If collision occurs within the timestep [0, 1), move is invalid
         # Note: We use t < 1 instead of t <= 1 because a collision at exactly t=1
         # means agents are just touching at the END of the timestep, which is acceptable
         collides = (t >= 0) and (t < 1)
 
         if self.debug and not collides:
             print(f"  [NO COLLISION] A{agent_id} vs A{other_id}: Collision at t={t:.3f} is outside the [0, 1) timestep.")
 
         if collides:
             if self.debug: print(f"  [COLLISION] A{agent_id} vs A{other_id}: Collision at t={t:.3f} is inside the [0, 1) timestep.")
             return False
 
         # Otherwise, the move is valid for this timestep.
         return True
 
    def _is_move_valid(self, agent_id: int, agent_start_pos: torch.Tensor, agent_candidate_pos: torch.Tensor,
                        planned_positions: List[torch.Tensor],
                        current_positions: List[torch.Tensor]) -> bool:
         """Check if a move is valid via continuous collision checking against all other agents."""
         for other_id in range(self.num_agents):
             if other_id == agent_id:
                 continue
             if not self._is_move_valid_against_one_agent(
                     agent_id, agent_start_pos, agent_candidate_pos, other_id, planned_positions, current_positions):
                 return False
         return True
 
    def _get_all_conflicting_agents(self, agent_id: int, candidate_pos: torch.Tensor,
                                     planned_positions: List[torch.Tensor],
                                     current_positions: List[torch.Tensor]) -> List[int]:
         """Get all agents that conflict with a candidate move."""
         conflicts = []
         agent_start_pos = current_positions[agent_id]
         for other_id in range(self.num_agents):
             if agent_id == other_id:
                 continue
 
             if not self._is_move_valid_against_one_agent(
                     agent_id, agent_start_pos, candidate_pos, other_id, planned_positions, current_positions):
                 conflicts.append(other_id)
         return conflicts
 
    def _positions_collide(self, pos1: torch.Tensor, pos2: torch.Tensor) -> bool:
         """Check if two positions collide using robot collision checker"""
         try:
             positions = torch.stack([pos1, pos2])
             collisions_pairwise, _ = self.reference_robot.check_rr_collisions(positions)
             return collisions_pairwise[..., 0, 1].item()
         except Exception:
             # Fallback to simple distance check
             robot_radius = getattr(self.reference_robot, 'radius', 0.1)
             return torch.norm(pos1 - pos2) < 2 * robot_radius
 
    def _try_priority_inheritance(self, agent_id: int, candidate_pos: torch.Tensor,
                                   planned_positions: List[torch.Tensor],
                                   agent_priorities: List[tuple], current_positions: List[torch.Tensor], timestep: int) -> bool:
         """Try priority inheritance to resolve conflicts"""
         # Find conflicting agents for the proposed move
         conflicting_agents = self._get_all_conflicting_agents(agent_id, candidate_pos, planned_positions, current_positions)
 
         # Get priority of current agent
         my_priority = next((p for p, aid in agent_priorities if aid == agent_id), float('inf'))
 
         # Check if current agent has higher priority than ALL conflicting agents
         for other_id in conflicting_agents:
             other_priority = next((p for p, aid in agent_priorities if aid == other_id), float('inf'))
             if my_priority >= other_priority:
                 # Cannot push an agent with equal or higher priority
                 return False
 
         # If we get here, we have priority over all conflicting agents. Try to make them move.
         # print(f"  Agent {agent_id} (p={my_priority:.2f}) pushing agents {conflicting_agents}")
 
         pushed_agents_new_pos = {}
 
         for other_id in conflicting_agents:
             # Ask this lower-priority agent to find a new move that avoids the high-priority agent's candidate_pos
             temp_planned_positions = planned_positions.copy()
             temp_planned_positions[agent_id] = candidate_pos
 
             # Also consider moves of other agents we have already pushed in this same step
             for pushed_agent_id, new_pos in pushed_agents_new_pos.items():
                 temp_planned_positions[pushed_agent_id] = new_pos
 
             alternative_found = False
             # Generate candidates for the other agent, but don't let it wait
             alternative_candidates = self._generate_move_candidates(other_id, current_positions[other_id], timestep)
 
             for alt_candidate in alternative_candidates:
                 if self._is_move_valid(other_id, current_positions[other_id], alt_candidate, temp_planned_positions, current_positions):
                     pushed_agents_new_pos[other_id] = alt_candidate
                     alternative_found = True
                     break
 
             if not alternative_found:
                 # This agent could not be pushed. The whole operation fails.
                 # print(f"  ✗ Push failed. Agent {other_id} could not be moved.")
                 return False
 
         # If we get here, all conflicting agents found a new spot. Commit the pushes.
         for agent_to_push_id, new_pos in pushed_agents_new_pos.items():
             planned_positions[agent_to_push_id] = new_pos
 
         print(f"  ✓ Push successful: Agent {agent_id} pushed {conflicting_agents}")
         return True
 
    def _create_constraints_from_planned_paths(self, planned_paths: List[torch.Tensor], agent_id: int) -> List[MultiPointConstraint]:
        """Create constraints from already planned agent paths (like PrioritizedPlanning)"""
        if len(planned_paths) == 0:
            return []
        
        q_l = []
        t_range_l = []
        
        for other_path in planned_paths:
            other_pos_all = self.reference_robot.get_position(other_path)
            # Create constraints for each timestep of the other agent's path
            for t_other in range(0, len(other_path), 1):
                t_agent = t_other  # Assume same time alignment for simplicity
                if 0 <= t_agent < 64:  # Within horizon
                    q_l.append(other_pos_all[t_other])
                    t_range_l.append((t_agent, t_agent + 1))
        
        if len(q_l) > 0:
            constraint = MultiPointConstraint(q_l=q_l, t_range_l=t_range_l)
            constraint.is_soft = False  # Hard constraints for priority
            return [constraint]
        return []
    
    def _count_conflicts_in_paths(self, paths: List[torch.Tensor]) -> int:
        """Count conflicts in a set of paths"""
        if len(paths) < 2:
            return 0
        
        padded_paths = global_pad_paths(paths, [0] * len(paths))
        return len(self._get_conflicts_from_paths(padded_paths))

    def _get_conflicts_from_paths(self, best_path_l: List[torch.Tensor]) -> List[Conflict]:
        """Get conflicts from paths using improved analytical TTC for spherical agents."""
        if len(best_path_l) < 2:
            return []

        conflicts = []
        max_len = max(len(p) for p in best_path_l)
        radius = getattr(self.reference_robot, 'radius', 0.05)
        safety_margin = 1.2
        collision_distance = 2 * radius * safety_margin

        for i in range(self.num_agents):
            for j in range(i + 1, self.num_agents):
                for t in range(max_len - 1):
                    # Agent i positions
                    if t < len(best_path_l[i]):
                        p_a_start = best_path_l[i][t][:2]
                        p_a_end = best_path_l[i][t+1][:2] if t+1 < len(best_path_l[i]) else p_a_start
                    else:
                        p_a_start = p_a_end = best_path_l[i][-1][:2]

                    # Agent j positions  
                    if t < len(best_path_l[j]):
                        p_b_start = best_path_l[j][t][:2]
                        p_b_end = best_path_l[j][t+1][:2] if t+1 < len(best_path_l[j]) else p_b_start
                    else:
                        p_b_start = p_b_end = best_path_l[j][-1][:2]

                    # Check for collision using the same method as planning
                    will_collide, min_dist = self._check_continuous_collision(
                        p_a_start, p_a_end, p_b_start, p_b_end
                    )

                    if will_collide:
                        # Create conflict at the collision point
                        conflicts.append(Conflict(
                            time=t + 0.5,  # Mid-timestep collision
                            agent_ids=[i, j], 
                            positions=[p_a_start, p_b_start]
                        ))

        return conflicts 

# --------------------------------------------------------------------
# NEW helper functions appended at end of class
# --------------------------------------------------------------------
    def _sample_mmf_rollout(self, agent_id: int, K: int = 32, horizon: int = 16) -> torch.Tensor:
        """Sample K rollouts with MMF and keep the one with best flow alignment cost."""
        model = getattr(self.low_level_planner_l[agent_id], 'model', None)
        if model is None:
            return None

        best_snippet = None
        best_cost = float('inf')

        start_pos = self.start_state_pos_l[agent_id].clone()
        goal_pos = self.goal_state_pos_l[agent_id].clone()

        for _ in range(K):
            pos = start_pos.clone()
            traj = []
            cost_acc = 0.0
            for t in range(horizon):
                # Query vector field
                state = torch.cat([pos, torch.zeros(2, **self.tensor_args)])
                x_t = state.view(1, 1, -1)
                t_flow = torch.tensor([t / float(horizon)], **self.tensor_args)
                try:
                    v_pred = model.predict_vector_field(x_t, t_flow)[0, 0][:2]
                except Exception:
                    v_pred = torch.zeros_like(pos)

                # Scale vector to reasonable step
                max_step = 0.1
                if torch.norm(v_pred) > max_step:
                    v_pred = v_pred / torch.norm(v_pred) * max_step

                next_pos = pos + v_pred
                traj.append(next_pos)

                # Accumulate alignment cost (distance between actual move and flow)
                cost_acc += torch.norm((next_pos - pos) - v_pred).item()

                pos = next_pos.clone()

            # Add small terminal cost towards goal to bias rollouts that approach goal
            cost_acc += torch.norm(goal_pos - pos).item()

            if cost_acc < best_cost:
                best_cost = cost_acc
                best_snippet = torch.stack(traj)  # shape [horizon,2]

        return best_snippet

    def _sample_mmf_rollouts(self, agent_id: int, K: int = 32, horizon: int = 16, keep_top_M: int = 5) -> List[torch.Tensor]:
        """Sample K rollouts and keep top M based on flow alignment cost"""
        model = getattr(self.low_level_planner_l[agent_id], 'model', None)
        if model is None:
            return []

        rollout_costs = []
        start_pos = self.start_state_pos_l[agent_id].clone()
        goal_pos = self.goal_state_pos_l[agent_id].clone()

        for rollout_idx in range(K):
            pos = start_pos.clone()
            traj = []
            cost_acc = 0.0
            
            for t in range(horizon):
                # Query vector field with some noise for diversity
                state = torch.cat([pos, torch.zeros(2, **self.tensor_args)])
                x_t = state.view(1, 1, -1)
                t_flow = torch.tensor([t / float(horizon)], **self.tensor_args)
                
                try:
                    v_pred = model.predict_vector_field(x_t, t_flow)[0, 0][:2]
                    # Add small noise for diversity
                    if rollout_idx > 0:
                        noise = torch.randn_like(v_pred) * 0.02
                        v_pred = v_pred + noise
                except Exception:
                    v_pred = torch.zeros_like(pos)

                # Scale vector
                max_step = 0.12  # Slightly larger for exploration
                if torch.norm(v_pred) > max_step:
                    v_pred = v_pred / torch.norm(v_pred) * max_step

                next_pos = pos + v_pred
                traj.append(next_pos)

                # Flow alignment cost
                cost_acc += torch.norm((next_pos - pos) - v_pred).item()
                pos = next_pos.clone()

            # Terminal cost
            cost_acc += torch.norm(goal_pos - pos).item() * 0.5
            
            rollout_costs.append((cost_acc, torch.stack(traj)))

        # Sort by cost and keep top M
        rollout_costs.sort(key=lambda x: x[0])
        return [traj for cost, traj in rollout_costs[:keep_top_M]]

    def _calculate_data_adherence(self, paths: List[torch.Tensor]) -> float:
        """Calculate how well the paths follow the ideal MMF trajectories"""
        if not hasattr(self, 'ideal_trajectories') or not paths:
            return 0.0
        
        total_adherence = 0.0
        for i, path in enumerate(paths):
            if i >= len(self.ideal_trajectories):
                continue
                
            ideal_traj = self.ideal_trajectories[i]
            min_len = min(len(path), len(ideal_traj))
            
            # Calculate average distance between actual and ideal positions
            distances = []
            for t in range(min_len):
                dist = torch.norm(path[t, :2] - ideal_traj[t, :2]).item()
                distances.append(dist)
            
            if distances:
                avg_dist = sum(distances) / len(distances)
                # Convert distance to adherence score (0-1, higher is better)
                adherence = max(0.0, 1.0 - avg_dist / 0.5)  # Normalize by expected max distance
                total_adherence += adherence
        
        return total_adherence / len(paths) if paths else 0.0

    def _get_flow_guided_alternatives(self, agent_id: int, current_pos: torch.Tensor, timestep: int) -> List[torch.Tensor]:
        """Use flow matching model to generate guided alternative moves"""
        alternatives = []
        
        try:
            model = getattr(self.low_level_planner_l[agent_id], 'model', None)
            if model is None:
                return alternatives
            
            # Query the flow field at current position
            state = torch.cat([current_pos, torch.zeros(2, **self.tensor_args)])
            x_t = state.view(1, 1, -1)
            t_flow = torch.tensor([timestep / 64.0], **self.tensor_args)
            
            # Get primary flow direction
            v_pred = model.predict_vector_field(x_t, t_flow)[0, 0][:2]
            
            if torch.norm(v_pred) < 1e-6:
                return alternatives
            
            # Normalize flow direction
            flow_dir = v_pred / torch.norm(v_pred)
            
            # Generate alternatives by perturbing the flow direction
            base_step = 0.1
            
            # Alternative 1: Slightly left of flow direction
            left_perp = torch.tensor([-flow_dir[1], flow_dir[0]], **self.tensor_args)
            alt1 = current_pos + (flow_dir + 0.3 * left_perp) * base_step
            alternatives.append(alt1)
            
            # Alternative 2: Slightly right of flow direction
            alt2 = current_pos + (flow_dir - 0.3 * left_perp) * base_step
            alternatives.append(alt2)
            
            # Alternative 3: Reduced flow step (more conservative)
            alt3 = current_pos + flow_dir * (base_step * 0.6)
            alternatives.append(alt3)
            
            # Alternative 4: Query flow field at slightly perturbed positions
            for offset in [0.05, -0.05]:
                perturbed_pos = current_pos + left_perp * offset
                perturbed_state = torch.cat([perturbed_pos, torch.zeros(2, **self.tensor_args)])
                perturbed_x_t = perturbed_state.view(1, 1, -1)
                
                try:
                    perturbed_v = model.predict_vector_field(perturbed_x_t, t_flow)[0, 0][:2]
                    if torch.norm(perturbed_v) > 1e-6:
                        perturbed_dir = perturbed_v / torch.norm(perturbed_v)
                        alt = current_pos + perturbed_dir * base_step
                        alternatives.append(alt)
                except:
                    pass
                    
        except Exception as e:
            print(f"Error generating flow alternatives: {e}")
        
        return alternatives
    
    def _get_goal_directed_alternatives(self, agent_id: int, current_pos: torch.Tensor, timestep: int) -> List[torch.Tensor]:
        """Generate goal-directed alternatives informed by flow field"""
        alternatives = []
        goal_pos = self.goal_state_pos_l[agent_id]
        goal_direction = goal_pos - current_pos
        
        if torch.norm(goal_direction) < 1e-6:
            return alternatives
        
        goal_dir_norm = goal_direction / torch.norm(goal_direction)
        
        # Try to blend goal direction with flow guidance
        try:
            model = getattr(self.low_level_planner_l[agent_id], 'model', None)
            if model is not None:
                state = torch.cat([current_pos, torch.zeros(2, **self.tensor_args)])
                x_t = state.view(1, 1, -1)
                t_flow = torch.tensor([timestep / 64.0], **self.tensor_args)
                flow_v = model.predict_vector_field(x_t, t_flow)[0, 0][:2]
                
                if torch.norm(flow_v) > 1e-6:
                    flow_dir_norm = flow_v / torch.norm(flow_v)
                    
                    # Blend goal and flow directions with different weights
                    for goal_weight in [0.7, 0.5, 0.3]:
                        flow_weight = 1.0 - goal_weight
                        blended_dir = goal_weight * goal_dir_norm + flow_weight * flow_dir_norm
                        blended_dir = blended_dir / torch.norm(blended_dir)
                        
                        for step_size in [0.12, 0.08]:
                            alt = current_pos + blended_dir * step_size
                            alternatives.append(alt)
        except:
            pass
        
        # Pure goal-directed alternatives with different step sizes
        for step_size in [0.15, 0.1, 0.05]:
            alt = current_pos + goal_dir_norm * step_size
            alternatives.append(alt)
        
        return alternatives
    
    def _calculate_flow_alignment_bonus(self, agent_id: int, current_pos: torch.Tensor, 
                                      next_pos: torch.Tensor, timestep: int) -> float:
        """Calculate bonus for moves that align well with flow field"""
        try:
            model = getattr(self.low_level_planner_l[agent_id], 'model', None)
            if model is None:
                return 0.0
            
            # Get flow direction at current position
            state = torch.cat([current_pos, torch.zeros(2, **self.tensor_args)])
            x_t = state.view(1, 1, -1)
            t_flow = torch.tensor([timestep / 64.0], **self.tensor_args)
            flow_v = model.predict_vector_field(x_t, t_flow)[0, 0][:2]
            
            if torch.norm(flow_v) < 1e-6:
                return 0.0
            
            # Calculate alignment between actual move and flow direction
            actual_move = next_pos - current_pos
            if torch.norm(actual_move) < 1e-6:
                return 0.0  # No bonus for waiting
            
            flow_dir_norm = flow_v / torch.norm(flow_v)
            move_dir_norm = actual_move / torch.norm(actual_move)
            
            alignment = torch.dot(flow_dir_norm, move_dir_norm).clamp(-1, 1).item()
            
            # Bonus ranges from 0 to 0.5 based on alignment
            bonus = max(0, alignment) * 0.5
            return bonus
            
        except:
            return 0.0

    def _flow_misalignment(self, pos: torch.Tensor, goal: torch.Tensor, t_norm: float, agent_id: int) -> float:
        """Return scalar in [0,2] where 0 means perfectly aligned with flow towards goal."""
        model = getattr(self.low_level_planner_l[agent_id], 'model', None)
        if model is None:
            return 1.0

        state = torch.cat([pos, torch.zeros(2, **self.tensor_args)])
        x_t = state.view(1, 1, -1)
        t_flow = torch.tensor([t_norm], **self.tensor_args)
        try:
            v_pred = model.predict_vector_field(x_t, t_flow)[0, 0][:2]
        except Exception:
            return 1.0

        dir_goal = goal - pos
        if torch.norm(dir_goal) < 1e-6 or torch.norm(v_pred) < 1e-6:
            return 1.0

        dir_goal = dir_goal / torch.norm(dir_goal)
        v_norm = v_pred / torch.norm(v_pred)
        alignment = torch.dot(dir_goal, v_norm).clamp(min=-1.0, max=1.0).item()
        return 1.0 - alignment  # 0 (perfect) .. 2 (opposite) 