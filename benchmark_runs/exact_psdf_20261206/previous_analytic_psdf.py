"""Polygon-Set Distance Field with an analytic, tie-aware pose gradient."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _tie_weights(values: Tensor, extremum: Tensor, dim: int) -> Tensor:
    """Distribute the derivative equally over the equal inputs of one reduction."""
    tied = values == extremum.unsqueeze(dim)
    count = tied.sum(dim, keepdim=True, dtype=values.dtype)
    return tied / count.clamp_min(1)


def _minimum_left_weight(left: Tensor, right: Tensor) -> Tensor:
    return 0.5 * ((left < right).to(left.dtype) + (left <= right).to(left.dtype))


def _cross(a: Tensor, b: Tensor) -> Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _point_segment(
    point: Tensor, start: Tensor, edge: Tensor, length_sq: Tensor
) -> tuple[Tensor, Tensor]:
    """Squared distance and its derivative with respect to the query point."""
    denominator = length_sq.squeeze(-1).clamp_min(1e-12)
    u = ((point - start) * edge).sum(-1) / denominator
    t = u.clamp(0, 1)[..., None]
    residual = point - (start + t * edge)
    distance_sq = residual.pow(2).sum(-1)
    # The regularized denominator makes the projected residual slightly
    # nonorthogonal to the edge. Include the projection derivative even then.
    in_segment = (u >= 0) & (u <= 1)
    correction = (residual * edge).sum(-1) * in_segment / denominator
    return distance_sq, 2.0 * (residual - correction.unsqueeze(-1) * edge)


class PSDF(nn.Module):
    """Return ``(distance[B], pose_gradient[B, 3])`` in world coordinates.

    The footprint vertices are convex and CCW in the robot body frame.
    Obstacle edge endpoints have shape (K, E, 2), their validity mask has
    shape (K, E), and poses have shape (B, 3) with columns x, y, and yaw.
    The gradient follows the active branch and averages ties within each
    reduction.
    An optional ``cluster_mask[K]`` excludes padded clusters from the minimum.
    """

    def __init__(self, verts: Tensor, eps: float = 1e-8):
        """
        verts (m,2) : CCW convex robot footprint vertices in **robot frame**
        eps         : small constant to avoid div-by-zero
        """
        super().__init__()

        V = verts.clone().detach()          # (m,2)
        m = V.shape[0]

        S  = torch.roll(V, -1, 0) - V                       # (m,2) edge vector
        LS = (S ** 2).sum(1, keepdim=True) + eps            # (m,1) |S|² + ε

        n  = F.normalize(torch.stack([-S[:, 1], S[:, 0]], 1), dim=1)  # (m,2)
        c  = -(n * V).sum(-1)                                # (m,)

        # ⇢ fixed footprint caches
        self.register_buffer("V",  V)        # (m,2)
        self.register_buffer("S",  S)        # (m,2)
        self.register_buffer("LS", LS)       # (m,1)
        self.register_buffer("n",  n)        # (m,2)
        self.register_buffer("c",  c)

        proj = V @ n.T
        self.register_buffer("poly_min", proj.amin(0))       # (m,)
        self.register_buffer("poly_max", proj.amax(0))       # (m,)

        self.inf = 1e12     # a *large* positive number for masking

    @staticmethod
    def _ray_inside(A_loc: Tensor, B_loc: Tensor, mask: Tensor) -> Tensor:
        """
        Odd–even rule (ray-casting) to decide if the point (0,0) lies
        inside a polygon given by *masked* segments (B,K,E,2).

        Returns:
            inside  (B,K)  True → (0,0) is inside that cluster
        """
        Ay, By = A_loc[..., 1], B_loc[..., 1]
        Ax, Bx = A_loc[..., 0], B_loc[..., 0]

        # 광선이 edge 와 y 높이 교차하는지
        crosses = ((Ay > 0) ^ (By > 0))                      # (B,K,E)
        # 교차점 x 좌표
        x_int   = Ax + (-Ay) * (Bx - Ax) / (By - Ay + 1e-12)
        crosses = crosses & (x_int > 0)                      # ray +x
        crosses = crosses & mask.unsqueeze(0)                # padding 제거

        # 홀짝 판정: odd → inside
        return (crosses.sum(-1) & 1).bool()                  # (B,K)

    def _separation(
        self, A: Tensor, edges: Tensor, points: Tensor, mask: Tensor, point_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        vertices = self.V.view(1, 1, 1, -1, 2)
        edge_length_sq = (edges**2).sum(-1, keepdim=True) + 1e-8
        robot_sq, robot_grad = _point_segment(
            vertices, A.unsqueeze(3), edges.unsqueeze(3), edge_length_sq.unsqueeze(3)
        )
        edge_valid = mask[None, :, :, None]
        robot_sq = robot_sq.masked_fill(~edge_valid, self.inf)
        per_vertex = robot_sq.amin(2)
        robot_min = per_vertex.amin(2)
        robot_weights = _tie_weights(robot_sq, per_vertex, 2)
        robot_weights = robot_weights.masked_fill(~edge_valid, 0.0)
        vertex_grad = (robot_grad * robot_weights.unsqueeze(-1)).sum(2)
        vertex_grad = vertex_grad * _tie_weights(per_vertex, robot_min, 2).unsqueeze(-1)
        robot_pose_grad = torch.cat(
            (vertex_grad.sum(2), _cross(self.V, vertex_grad).sum(2, keepdim=True)), -1
        )

        obstacle_sq, obstacle_grad = _point_segment(
            points.unsqueeze(3),
            vertices,
            self.S.view(1, 1, 1, -1, 2),
            self.LS.view(1, 1, 1, -1, 1),
        )
        point_valid = point_mask[None, :, :, None]
        obstacle_sq = obstacle_sq.masked_fill(~point_valid, self.inf)
        per_point = obstacle_sq.amin(3)
        obstacle_min = per_point.amin(2)
        obstacle_weights = _tie_weights(obstacle_sq, per_point, 3)
        obstacle_weights = obstacle_weights.masked_fill(~point_valid, 0.0)
        # Moving the robot moves obstacle points in the opposite direction
        # in its body frame. Heading acts about the corresponding query point.
        point_grad = -(obstacle_grad * obstacle_weights.unsqueeze(-1)).sum(3)
        point_grad = point_grad * _tie_weights(per_point, obstacle_min, 2).unsqueeze(-1)
        obstacle_pose_grad = torch.cat(
            (point_grad.sum(2), _cross(points, point_grad).sum(2, keepdim=True)), -1
        )

        distance_sq = torch.minimum(robot_min, obstacle_min)
        distance = distance_sq.clamp_min(1e-12).sqrt()
        left = _minimum_left_weight(robot_min, obstacle_min)
        grad_sq = (
            left.unsqueeze(-1) * robot_pose_grad
            + (1 - left).unsqueeze(-1) * obstacle_pose_grad
        )
        scale = 0.5 * (distance_sq >= 1e-12) / distance
        return distance, grad_sq * scale.unsqueeze(-1)

    def _penetration(
        self, A: Tensor, edges: Tensor, points: Tensor, mask: Tensor, point_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        # SAT axes attached to the robot. The average of the tied endpoints
        # suffices because projection yaw derivatives are linear in position.
        point_valid = point_mask[None, :, :, None]
        projections = points @ self.n.T
        low_values = projections.masked_fill(~point_valid, self.inf)
        high_values = projections.masked_fill(~point_valid, -self.inf)
        low = low_values.amin(2)
        high = high_values.amax(2)
        poly_left = high - self.poly_min
        poly_right = self.poly_max - low
        overlap_poly = torch.minimum(poly_left, poly_right)
        low_weights = _tie_weights(low_values, low, 2).masked_fill(~point_valid, 0.0)
        high_weights = _tie_weights(high_values, high, 2).masked_fill(~point_valid, 0.0)
        low_points = low_weights.transpose(-1, -2) @ points
        high_points = high_weights.transpose(-1, -2) @ points
        poly_mix = _minimum_left_weight(poly_left, poly_right)
        poly_xy = (1 - 2 * poly_mix).unsqueeze(-1) * self.n
        poly_yaw = (
            poly_mix * _cross(self.n, high_points)
            + (1 - poly_mix) * _cross(low_points, self.n)
        )

        # SAT axes attached to obstacle edges. On each such axis all obstacle
        # endpoints have the same translation derivative and zero yaw derivative:
        # the endpoint and the axis rotate together. No pairwise Jacobian is needed.
        edge_valid = mask.unsqueeze(0)
        valid_edges = edges.masked_fill(~edge_valid.unsqueeze(-1), 0.0)
        axes = F.normalize(
            torch.stack((-valid_edges[..., 1], valid_edges[..., 0]), -1),
            dim=-1,
            eps=1e-12,
        )
        projections = axes @ self.V.T
        low_values = projections.masked_fill(~edge_valid.unsqueeze(-1), self.inf)
        high_values = projections.masked_fill(~edge_valid.unsqueeze(-1), -self.inf)
        robot_low = low_values.amin(-1)
        robot_high = high_values.amax(-1)
        A_masked = A.masked_fill(~edge_valid.unsqueeze(-1), self.inf)
        all_projections = (axes.unsqueeze(3) * A_masked.unsqueeze(2)).sum(-1)
        projection_valid = mask[None, :, None, :]
        obstacle_low = all_projections.masked_fill(~projection_valid, self.inf).amin(-1)
        obstacle_high = all_projections.masked_fill(~projection_valid, -self.inf).amax(-1)
        seg_left = obstacle_high - robot_low
        seg_right = robot_high - obstacle_low
        overlap_seg = torch.minimum(seg_left, seg_right).masked_fill(~edge_valid, self.inf)
        low_vertices = _tie_weights(low_values, robot_low, -1) @ self.V
        high_vertices = _tie_weights(high_values, robot_high, -1) @ self.V
        seg_mix = _minimum_left_weight(seg_left, seg_right)
        seg_xy = (1 - 2 * seg_mix).unsqueeze(-1) * axes
        seg_yaw = (
            (1 - seg_mix) * _cross(high_vertices, axes)
            - seg_mix * _cross(low_vertices, axes)
        )

        overlaps = torch.cat((overlap_poly, overlap_seg), 2)
        separated = (overlaps < -1e-6).any(2)
        least_overlap = overlaps.amin(2)
        weights = _tie_weights(overlaps, least_overlap, 2) * (least_overlap >= 0).unsqueeze(-1)
        poly_weights, seg_weights = weights.split((self.V.size(0), A.size(2)), dim=2)
        seg_weights = seg_weights.masked_fill(~edge_valid, 0.0)
        xy = (
            (poly_weights.unsqueeze(-1) * poly_xy).sum(2)
            + (seg_weights.unsqueeze(-1) * seg_xy).sum(2)
        )
        yaw = (poly_weights * poly_yaw).sum(2) + (seg_weights * seg_yaw).sum(2)
        return least_overlap.clamp_min(0.0), separated, torch.cat((xy, yaw.unsqueeze(-1)), -1)

    @torch.no_grad()
    def forward(
        self,
        A: Tensor,
        B: Tensor,
        mask: Tensor,
        poses: Tensor,
        *,
        cluster_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        batch, clusters, edges = poses.size(0), *A.shape[:2]
        cos, sin = poses[:, 2].cos(), poses[:, 2].sin()
        rotation = torch.stack((torch.stack((cos, sin), 1), torch.stack((-sin, cos), 1)), 1)
        xy = poses[:, :2].view(batch, 1, 1, 2)
        axes = rotation.transpose(1, 2)
        A_rel = (A.unsqueeze(0) - xy).view(batch, -1, 2)
        A_loc = torch.bmm(A_rel, axes).view(batch, clusters, edges, 2)
        B_rel = (B.unsqueeze(0) - xy).view(batch, -1, 2)
        B_loc = torch.bmm(B_rel, axes).view(batch, clusters, edges, 2)
        obstacle_edges = B_loc - A_loc
        points = torch.cat((A_loc, B_loc), 2)
        point_mask = torch.cat((mask, mask), 1)

        distance, distance_grad = self._separation(
            A_loc, obstacle_edges, points, mask, point_mask
        )
        overlap, separated, overlap_grad = self._penetration(
            A_loc, obstacle_edges, points, mask, point_mask
        )
        inside = self._ray_inside(A_loc, B_loc, mask)
        separated = separated & ~inside
        per_cluster = torch.where(separated, distance, torch.where(inside, -distance, -overlap))
        per_cluster_grad = torch.where(
            separated.unsqueeze(-1),
            distance_grad,
            torch.where(inside.unsqueeze(-1), -distance_grad, -overlap_grad),
        )
        if cluster_mask is not None:
            # Padded clusters must not win the minimum or participate in ties.
            per_cluster = per_cluster.masked_fill(~cluster_mask, torch.inf)
            per_cluster_grad = per_cluster_grad.masked_fill(~cluster_mask[:, None], 0.0)
        signed_distance = per_cluster.amin(1)
        weights = _tie_weights(per_cluster, signed_distance, 1)
        body_grad = (weights.unsqueeze(-1) * per_cluster_grad).sum(1)
        world_xy = torch.bmm(body_grad[:, None, :2], rotation).squeeze(1)
        gradient = torch.cat((world_xy, body_grad[:, 2:]), -1)
        return signed_distance, gradient
