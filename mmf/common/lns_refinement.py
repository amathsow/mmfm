"""
Large Neighborhood Search (LNS) based collision refinement for multi-agent planning.

Inspired by MAPF-LNS: https://github.com/Jiaoyang-Li/MAPF-LNS2

The key idea:
1. Build a collision graph identifying which agents collide
2. Select a neighborhood of colliding agents
3. Replan only those agents with increased guidance
4. Repeat until collision-free or max iterations reached

License: MIT (c) 2025 Amath SOW
"""

import torch
import numpy as np
from typing import List, Set, Tuple, Dict
from collections import defaultdict


class CollisionGraph:
    """
    Represents collision relationships between agents as an undirected graph.
    
    Nodes: Agent indices
    Edges: Collision between two agents
    """
    
    def __init__(self, n_agents: int):
        """
        Args:
            n_agents: Total number of agents
        """
        self.n_agents = n_agents
        self.edges = set()  # Set of (agent_i, agent_j) tuples where i < j
        self.adjacency = defaultdict(set)  # agent_id -> set of colliding agent_ids
    
    def add_collision(self, agent_i: int, agent_j: int):
        """Add a collision edge between two agents"""
        if agent_i == agent_j:
            return
        
        # Ensure i < j for consistent storage
        i, j = (agent_i, agent_j) if agent_i < agent_j else (agent_j, agent_i)
        
        self.edges.add((i, j))
        self.adjacency[i].add(j)
        self.adjacency[j].add(i)
    
    def get_colliding_agents(self) -> Set[int]:
        """Get all agents involved in collisions"""
        return set(self.adjacency.keys())
    
    def get_connected_components(self) -> List[Set[int]]:
        """
        Find connected components in the collision graph using BFS.
        Each component is a group of agents that directly or indirectly collide.
        
        Returns:
            List of sets, each set contains agent indices in a connected component
        """
        visited = set()
        components = []
        
        for agent_id in self.get_colliding_agents():
            if agent_id in visited:
                continue
            
            # BFS to find all agents in this component
            component = set()
            queue = [agent_id]
            
            while queue:
                current = queue.pop(0)
                if current in visited:
                    continue
                
                visited.add(current)
                component.add(current)
                
                # Add all neighbors to queue
                for neighbor in self.adjacency[current]:
                    if neighbor not in visited:
                        queue.append(neighbor)
            
            components.append(component)
        
        # Sort components by size (largest first)
        components.sort(key=len, reverse=True)
        return components
    
    def get_agent_collision_count(self, agent_id: int) -> int:
        """Get number of collisions for a specific agent"""
        return len(self.adjacency[agent_id])
    
    def has_collisions(self) -> bool:
        """Check if there are any collisions"""
        return len(self.edges) > 0
    
    def __repr__(self):
        return f"CollisionGraph(agents={self.n_agents}, collisions={len(self.edges)})"


def build_collision_graph(paths: torch.Tensor, robot, task, collision_threshold: float = 0.0) -> CollisionGraph:
    """
    Build a collision graph from agent paths.
    
    Args:
        paths: Tensor of shape [n_agents, horizon, state_dim] (unnormalized trajectories)
        robot: Robot instance for collision checking
        task: Task instance with collision checking utilities
        collision_threshold: Distance threshold for collision (default: 0.0 = touching)
    
    Returns:
        CollisionGraph representing collision relationships
    """
    n_agents = paths.shape[0]
    graph = CollisionGraph(n_agents)
    
    # Check pairwise collisions between agents
    for i in range(n_agents):
        for j in range(i + 1, n_agents):
            if check_pairwise_collision(paths[i], paths[j], robot, collision_threshold):
                graph.add_collision(i, j)
    
    return graph


def check_pairwise_collision(path_i: torch.Tensor, path_j: torch.Tensor, 
                             robot, collision_threshold: float = 0.0) -> bool:
    """
    Check if two paths collide at any timestep.
    
    Args:
        path_i: Tensor of shape [horizon, state_dim]
        path_j: Tensor of shape [horizon, state_dim]
        robot: Robot instance (for radius, etc.)
        collision_threshold: Distance threshold for collision
    
    Returns:
        True if paths collide, False otherwise
    """
    # Extract positions (assuming first 2 or 3 dims are positions)
    pos_i = path_i[:, :2]  # [horizon, 2] for 2D planar
    pos_j = path_j[:, :2]
    
    # Compute distances at each timestep
    distances = torch.norm(pos_i - pos_j, dim=1)  # [horizon]
    
    # Collision if distance < 2 * robot_radius + threshold
    collision_distance = 2 * robot.radius + collision_threshold
    
    return torch.any(distances < collision_distance).item()


def select_lns_neighborhood(collision_graph: CollisionGraph, 
                           max_neighborhood_size: int = 5,
                           strategy: str = 'largest_component') -> Set[int]:
    """
    Select a neighborhood of agents to replan using LNS.
    
    Args:
        collision_graph: CollisionGraph representing collisions
        max_neighborhood_size: Maximum number of agents to replan together
        strategy: Selection strategy:
            - 'largest_component': Select agents from largest connected component
            - 'most_collisions': Select agents with most collisions
            - 'random_component': Select a random connected component
    
    Returns:
        Set of agent indices to replan
    """
    if not collision_graph.has_collisions():
        return set()
    
    if strategy == 'largest_component':
        components = collision_graph.get_connected_components()
        if not components:
            return set()
        
        # Take largest component, limited to max size
        largest = components[0]
        if len(largest) <= max_neighborhood_size:
            return largest
        
        # If component too large, select agents with most collisions
        agents_with_counts = [(agent, collision_graph.get_agent_collision_count(agent)) 
                             for agent in largest]
        agents_with_counts.sort(key=lambda x: x[1], reverse=True)
        return set([agent for agent, _ in agents_with_counts[:max_neighborhood_size]])
    
    elif strategy == 'most_collisions':
        # Select agents with highest collision counts
        colliding_agents = collision_graph.get_colliding_agents()
        agents_with_counts = [(agent, collision_graph.get_agent_collision_count(agent)) 
                             for agent in colliding_agents]
        agents_with_counts.sort(key=lambda x: x[1], reverse=True)
        return set([agent for agent, _ in agents_with_counts[:max_neighborhood_size]])
    
    elif strategy == 'random_component':
        # Select a random component
        components = collision_graph.get_connected_components()
        if not components:
            return set()
        
        import random
        selected = random.choice(components)
        if len(selected) <= max_neighborhood_size:
            return selected
        
        # If too large, sample randomly
        return set(random.sample(list(selected), max_neighborhood_size))
    
    else:
        raise ValueError(f"Unknown LNS strategy: {strategy}")


def print_collision_graph_summary(collision_graph: CollisionGraph):
    """Print a summary of the collision graph for debugging"""
    print(f"\n{'='*70}")
    print(f"Collision Graph Summary:")
    print(f"{'='*70}")
    print(f"Total agents: {collision_graph.n_agents}")
    print(f"Agents with collisions: {len(collision_graph.get_colliding_agents())}")
    print(f"Total collision pairs: {len(collision_graph.edges)}")
    
    components = collision_graph.get_connected_components()
    if components:
        print(f"\nConnected components: {len(components)}")
        for i, comp in enumerate(components[:5]):  # Show first 5
            print(f"  Component {i+1}: {len(comp)} agents - {sorted(list(comp))[:10]}")
            if len(comp) > 10:
                print(f"    ... and {len(comp)-10} more")
    else:
        print("\n✓ No collisions!")
    print(f"{'='*70}\n")

