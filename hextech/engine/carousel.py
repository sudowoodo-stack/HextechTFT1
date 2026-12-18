"""Carousel Ring Physics Tracker & 3-Signal Barrier/Cage Navigation State Machine."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _wrap_angle(angle: float) -> float:
    """Wrap angle in radians strictly into [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _xy_to_polar(
    xy: Tuple[float, float],
    center_xy: Tuple[float, float],
    ring_radii: Tuple[float, float],
) -> Tuple[float, float]:
    """Convert screen (x, y) into normalized elliptical polar (theta, rho)."""
    dx = (float(xy[0]) - float(center_xy[0])) / max(1.0, float(ring_radii[0]))
    dy = (float(xy[1]) - float(center_xy[1])) / max(1.0, float(ring_radii[1]))
    return math.atan2(dy, dx), math.hypot(dx, dy)


def _polar_to_xy(
    theta: float,
    rho: float,
    center_xy: Tuple[float, float],
    ring_radii: Tuple[float, float],
) -> Tuple[int, int]:
    """Convert normalized elliptical polar (theta, rho) back to integer screen (x, y)."""
    return (
        int(round(float(center_xy[0]) + math.cos(theta) * rho * float(ring_radii[0]))),
        int(round(float(center_xy[1]) + math.sin(theta) * rho * float(ring_radii[1]))),
    )


def _angular_span(angles: List[float]) -> float:
    """Return minimal arc span (in [0, 2*pi]) covered by a set of angles on the unit circle."""
    if len(angles) < 2:
        return 0.0
    norm = sorted((a % (2.0 * math.pi)) for a in angles)
    max_gap = 0.0
    for i in range(len(norm) - 1):
        g = norm[i + 1] - norm[i]
        if g > max_gap:
            max_gap = g
    wrap_gap = (2.0 * math.pi - norm[-1]) + norm[0]
    if wrap_gap > max_gap:
        max_gap = wrap_gap
    return max(0.0, 2.0 * math.pi - max_gap)


@dataclass
class CarouselSlotTrack:
    """Persistent multi-frame track for one champion/item pedestal on the rotating Carousel ring."""

    track_id: int
    theta: float
    rho: float = 1.0
    key_votes: Dict[str, float] = field(default_factory=dict)
    cost_votes: Dict[int, float] = field(default_factory=dict)
    last_seen_ts: float = 0.0
    omega_samples: List[float] = field(default_factory=list)
    age_s: float = 0.0
    first_seen_ts: float = 0.0
    last_score: float = 0.0
    last_xy: Tuple[int, int] = (0, 0)
    is_static: bool = False

    @property
    def best_key(self) -> str:
        if not self.key_votes:
            return ""
        return max(self.key_votes.items(), key=lambda kv: kv[1])[0]

    @property
    def best_cost(self) -> Optional[int]:
        if not self.cost_votes:
            return None
        return max(self.cost_votes.items(), key=lambda kv: kv[1])[0]


class CarouselRingTracker:
    """Multi-frame Carousel physics tracker: auto-direction ω, static FP purge, kinematic Tactician gate & online ellipse fit."""

    DEFAULT_OMEGA = -0.33  # rad/s (auto-adapts to CW + or CCW - within 3 frames)
    OMEGA_MIN_ABS = 0.08
    OMEGA_MAX_ABS = 0.85
    OCCLUSION_CARRY_S = 0.45
    STATIC_PURGE_AGE_S = 0.50
    STATIC_PURGE_OMEGA = 0.05

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._tracks: Dict[int, CarouselSlotTrack] = {}
        self._next_track_id: int = 1
        self.omega: float = self.DEFAULT_OMEGA
        self._omega_initialized: bool = False
        self._sign_flip_streak: int = 0
        self._last_update_ts: float = 0.0

        # Nominal & online-refined ellipse parameters (calibrated to live UE 5.7 Carousel ring)
        self._nom_center: Optional[Tuple[float, float]] = None
        self._nom_radii: Optional[Tuple[float, float]] = None
        self._center_xy: Tuple[float, float] = (960.0, 410.0)
        self._ring_radii: Tuple[float, float] = (225.0, 142.0)
        self._ring_samples: List[Tuple[float, float, float]] = []  # (gx, gy, theta)
        self._last_fit_sample_cnt: int = 0

        # Tactician temporal kinematic gate & dead-reckoning state
        self._tac_xy: Optional[Tuple[float, float]] = None
        self._tac_vel: Tuple[float, float] = (0.0, 0.0)
        self._tac_last_ts: float = 0.0
        self._tac_missed_frames: int = 0
        self._v_tactician_ref: float = 335.0  # 1080p-ref px/s, clamped [240, 460]

    def _fit_ellipse_regularized(self, scale: float) -> None:
        """Online regularized axis-aligned ellipse fit once >=25 moving samples span >=2.0 rad (clamped ±25*s)."""
        if self._nom_center is None or self._nom_radii is None:
            return
        n = len(self._ring_samples)
        if n < 25 or (n - self._last_fit_sample_cnt) < 5:
            return
        span = _angular_span([s[2] for s in self._ring_samples])
        if span < 2.0:
            return

        self._last_fit_sample_cnt = n
        s = max(0.35, float(scale or 1.0))
        cx0, cy0 = self._nom_center
        rx0, ry0 = self._nom_radii
        p0 = np.array([cx0, cy0, rx0, ry0], dtype=np.float64)
        p = np.array([self._center_xy[0], self._center_xy[1], self._ring_radii[0], self._ring_radii[1]], dtype=np.float64)

        xs = np.array([pt[0] for pt in self._ring_samples], dtype=np.float64)
        ys = np.array([pt[1] for pt in self._ring_samples], dtype=np.float64)
        max_shift = 25.0 * s
        # Dimensionless Tikhonov regularization (~2 virtual prior samples) keeping fit well-conditioned on 2+ rad arcs
        reg_x = 2.0 / max(1.0, rx0 * rx0)
        reg_y = 2.0 / max(1.0, ry0 * ry0)
        W_reg = np.diag([reg_x, reg_y, reg_x, reg_y])

        for _ in range(4):
            cx, cy, rx, ry = float(p[0]), float(p[1]), max(40.0 * s, float(p[2])), max(30.0 * s, float(p[3]))
            dx = xs - cx
            dy = ys - cy
            ux = dx / rx
            uy = dy / ry
            f = ux * ux + uy * uy - 1.0

            # Huber-like reweighting to resist stray outlier pedestals
            abs_f = np.abs(f)
            w = np.where(abs_f <= 0.25, 1.0, 0.25 / np.maximum(abs_f, 1e-6))

            J = np.empty((n, 4), dtype=np.float64)
            J[:, 0] = -2.0 * dx / (rx * rx)
            J[:, 1] = -2.0 * dy / (ry * ry)
            J[:, 2] = -2.0 * (dx * dx) / (rx * rx * rx)
            J[:, 3] = -2.0 * (dy * dy) / (ry * ry * ry)

            Jw = J * w[:, None]
            H = Jw.T @ J + W_reg
            g = Jw.T @ f + W_reg @ (p - p0)
            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            p = p + np.clip(dp, -12.0 * s, 12.0 * s)
            p = np.clip(p, p0 - max_shift, p0 + max_shift)
            if float(np.linalg.norm(dp)) < 0.05 * s:
                break

        self._center_xy = (float(p[0]), float(p[1]))
        self._ring_radii = (max(60.0 * s, float(p[2])), max(40.0 * s, float(p[3])))

    def _update_tactician(
        self,
        scan_res: Dict[str, Any],
        now: float,
        dt_frame: float,
        scale: float,
    ) -> Optional[Tuple[int, int]]:
        """Temporal kinematic gate among ally_candidates + 2-frame/0.25s dead-reckoning + EMA speed."""
        s = max(0.35, float(scale or 1.0))
        cands = list(scan_res.get("ally_candidates") or [])
        if not cands and scan_res.get("tactician_xy") is not None:
            cands = [{"xy": scan_res["tactician_xy"], "bar_rect": (0, 0, 0, 0), "score": 1.0}]

        if self._tac_xy is None:
            if not cands:
                return None
            best = max(cands, key=lambda c: float(c.get("score", 0.0)))
            bx, by = best["xy"]
            self._tac_xy = (float(bx), float(by))
            self._tac_vel = (0.0, 0.0)
            self._tac_last_ts = now
            self._tac_missed_frames = 0
            return (int(round(bx)), int(round(by)))

        dt_tac = max(0.0, now - self._tac_last_ts)
        max_jump = 480.0 * s * dt_tac + 65.0 * s
        reacquire_open = dt_tac > 0.60

        gated: List[Tuple[float, Tuple[int, int], float]] = []
        for c in cands:
            cxy = c.get("xy")
            if not cxy:
                continue
            dist = math.hypot(float(cxy[0]) - self._tac_xy[0], float(cxy[1]) - self._tac_xy[1])
            if dist <= max_jump or reacquire_open:
                rank_sc = float(c.get("score", 1.0)) - 0.004 * (dist / s)
                gated.append((rank_sc, (int(cxy[0]), int(cxy[1])), dist))

        if gated:
            gated.sort(key=lambda t: t[0], reverse=True)
            _, (mx, my), dist = gated[0]
            if 0.025 <= dt_tac <= 0.50:
                vx = (float(mx) - self._tac_xy[0]) / dt_tac
                vy = (float(my) - self._tac_xy[1]) / dt_tac
                self._tac_vel = (0.5 * self._tac_vel[0] + 0.5 * vx, 0.5 * self._tac_vel[1] + 0.5 * vy)
                speed_px = dist / dt_tac
                if dist >= 10.0 * s and speed_px >= 120.0 * s:
                    inst_ref = max(240.0, min(460.0, speed_px / s))
                    self._v_tactician_ref = max(240.0, min(460.0, 0.75 * self._v_tactician_ref + 0.25 * inst_ref))
            else:
                self._tac_vel = (0.0, 0.0)
            self._tac_xy = (float(mx), float(my))
            self._tac_last_ts = now
            self._tac_missed_frames = 0
            return (mx, my)

        # No valid candidate passed kinematic gate -> dead-reckon up to 2 missed frames (<= 0.25s)
        self._tac_missed_frames += 1
        if self._tac_missed_frames <= 2 and (now - self._tac_last_ts) <= 0.25:
            step_dt = min(0.15, max(0.0, dt_frame))
            px = self._tac_xy[0] + self._tac_vel[0] * step_dt
            py = self._tac_xy[1] + self._tac_vel[1] * step_dt
            self._tac_xy = (px, py)
            self._tac_vel = (self._tac_vel[0] * 0.75, self._tac_vel[1] * 0.75)
            return (int(round(px)), int(round(py)))

        if (now - self._tac_last_ts) > 0.50:
            self._tac_xy = None
            self._tac_vel = (0.0, 0.0)
        return None

    def update(self, scan_res: Dict[str, Any], now: float, scale: float) -> Dict[str, Any]:
        """Ingest one vision scan frame and output temporally tracked ring items, ω, and Tactician state."""
        s = max(0.35, float(scale or 1.0))
        dt_frame = max(0.0, now - self._last_update_ts) if self._last_update_ts > 0.0 else 0.0

        # Seed nominal ellipse on first valid scan (or scale change)
        raw_center = scan_res.get("center_xy")
        raw_radii = scan_res.get("ring_radii")
        if raw_center is not None:
            nom_c = (float(raw_center[0]), float(raw_center[1]))
            nom_r = (
                (float(raw_radii[0]), float(raw_radii[1]))
                if raw_radii is not None
                else (245.0 * s, 170.0 * s)
            )
            if self._nom_center is None:
                self._nom_center = nom_c
                self._nom_radii = nom_r
                self._center_xy = nom_c
                self._ring_radii = nom_r

        center_xy = self._center_xy
        ring_radii = self._ring_radii

        tac_xy = self._update_tactician(scan_res, now, dt_frame, s)
        enemies_xy = list(scan_res.get("enemy_tacticians_xy") or [])

        # Convert current frame detections to normalized polar coordinates
        raw_items = list(scan_res.get("items") or [])
        dets: List[Dict[str, Any]] = []
        for it in raw_items:
            xy = it.get("xy")
            if not xy:
                continue
            gx, gy = int(round(xy[0])), int(round(xy[1]))
            th, rh = _xy_to_polar((gx, gy), center_xy, ring_radii)
            dets.append({
                "key": str(it.get("key") or ""),
                "score": float(it.get("score") or 0.70),
                "xy": (gx, gy),
                "theta": th,
                "rho": rh,
                "champ_cost": it.get("champ_cost"),
            })

        # 1) Associate detections with ACTIVE (non-static) tracks first via minimum-cost angular matching
        active_tids = [tid for tid, tr in self._tracks.items() if not tr.is_static]
        static_tids = [tid for tid, tr in self._tracks.items() if tr.is_static]

        pair_costs: List[Tuple[float, int, int]] = []
        for tid in active_tids:
            tr = self._tracks[tid]
            dt_tr = max(0.0, now - tr.last_seen_ts)
            if self._omega_initialized:
                theta_pred = _wrap_angle(tr.theta + self.omega * dt_tr)
                ang_gate = min(0.42, max(0.18, 0.55 * dt_tr + 0.14))
            else:
                # Before angular direction is confirmed, associate around last theta so CW/CCW both match cleanly
                theta_pred = tr.theta
                ang_gate = min(0.46, max(0.24, 0.90 * dt_tr + 0.14))

            tr_key = tr.best_key
            for di, det in enumerate(dets):
                ang_err = abs(_wrap_angle(det["theta"] - theta_pred))
                rho_err = abs(det["rho"] - tr.rho)
                if ang_err > ang_gate or rho_err > 0.38:
                    continue
                key_bonus = -0.08 if (det["key"] and det["key"] == tr_key) else 0.0
                pair_costs.append((ang_err + 0.15 * rho_err + key_bonus, tid, di))

        pair_costs.sort(key=lambda t: t[0])
        matched_tids: set[int] = set()
        matched_dets: set[int] = set()
        inlier_omegas: List[float] = []

        for _, tid, di in pair_costs:
            if tid in matched_tids or di in matched_dets:
                continue
            matched_tids.add(tid)
            matched_dets.add(di)
            tr = self._tracks[tid]
            det = dets[di]

            dt_tr = now - tr.last_seen_ts
            if dt_tr >= 0.02:
                w_ij = _wrap_angle(det["theta"] - tr.theta) / dt_tr
                tr.omega_samples.append(w_ij)
                if len(tr.omega_samples) > 12:
                    tr.omega_samples = tr.omega_samples[-12:]
                if self.OMEGA_MIN_ABS <= abs(w_ij) <= self.OMEGA_MAX_ABS:
                    inlier_omegas.append(w_ij)
                    if 0.65 <= det["rho"] <= 1.35:
                        self._ring_samples.append((float(det["xy"][0]), float(det["xy"][1]), det["theta"]))
                        if len(self._ring_samples) > 180:
                            self._ring_samples = self._ring_samples[-180:]

            tr.theta = det["theta"]
            tr.rho = 0.65 * tr.rho + 0.35 * det["rho"]
            tr.last_seen_ts = now
            tr.age_s = max(0.0, now - tr.first_seen_ts)
            tr.last_score = det["score"]
            tr.last_xy = det["xy"]
            if det["key"]:
                for k_old in list(tr.key_votes.keys()):
                    tr.key_votes[k_old] *= 0.92
                tr.key_votes[det["key"]] = tr.key_votes.get(det["key"], 0.0) + max(0.1, det["score"])
            if det["champ_cost"] is not None:
                c_int = int(det["champ_cost"])
                tr.cost_votes[c_int] = tr.cost_votes.get(c_int, 0.0) + 1.0

        # 2) Median-filtered EMA update for global ring ω (auto-detects CW + or CCW - within 3 frames)
        if inlier_omegas:
            med_w = float(np.median(inlier_omegas))
            if not self._omega_initialized:
                same_sign = [w for w in inlier_omegas if (w >= 0.0) == (med_w >= 0.0)]
                if len(same_sign) >= 2 and len(same_sign) >= int(len(inlier_omegas) * 0.6):
                    self.omega = float(np.median(same_sign))
                    self._omega_initialized = True
                    self._sign_flip_streak = 0
                elif (med_w >= 0.0) != (self.omega >= 0.0):
                    self._sign_flip_streak += 1
                    if self._sign_flip_streak >= 2:
                        self.omega = med_w
                        self._omega_initialized = True
                        self._sign_flip_streak = 0
                    else:
                        self.omega = 0.50 * self.omega + 0.50 * med_w
                else:
                    self.omega = 0.75 * self.omega + 0.25 * med_w
                    self._omega_initialized = True
                    self._sign_flip_streak = 0
            else:
                if (med_w >= 0.0) != (self.omega >= 0.0):
                    self._sign_flip_streak += 1
                    if self._sign_flip_streak >= 2:
                        self.omega = med_w
                        self._sign_flip_streak = 0
                else:
                    self._sign_flip_streak = 0
                    self.omega = 0.75 * self.omega + 0.25 * med_w

            # Clamp magnitude safely into valid carousel velocity bounds
            w_sign = 1.0 if self.omega >= 0.0 else -1.0
            self.omega = w_sign * max(self.OMEGA_MIN_ABS, min(self.OMEGA_MAX_ABS, abs(self.omega)))

        # 3) Match remaining detections against already-suppressed static spots so static FPs don't respawn
        for di, det in enumerate(dets):
            if di in matched_dets:
                continue
            suppressed = False
            for stid in static_tids:
                st = self._tracks.get(stid)
                if st is None:
                    continue
                if abs(_wrap_angle(det["theta"] - st.theta)) <= 0.06 and abs(det["rho"] - st.rho) <= 0.12:
                    st.last_seen_ts = now
                    st.age_s = max(0.0, now - st.first_seen_ts)
                    suppressed = True
                    break
            if suppressed:
                matched_dets.add(di)
                continue

            # Spawn new active track for genuinely new unmatched detection
            tid_new = self._next_track_id
            self._next_track_id += 1
            kv = {det["key"]: max(0.1, det["score"])} if det["key"] else {}
            cv = {int(det["champ_cost"]): 1.0} if det["champ_cost"] is not None else {}
            self._tracks[tid_new] = CarouselSlotTrack(
                track_id=tid_new,
                theta=det["theta"],
                rho=det["rho"],
                key_votes=kv,
                cost_votes=cv,
                last_seen_ts=now,
                omega_samples=[],
                age_s=0.0,
                first_seen_ts=now,
                last_score=det["score"],
                last_xy=det["xy"],
                is_static=False,
            )
            matched_tids.add(tid_new)

        # 4) Occlusion carry-over (0.45s), static false-positive purging & garbage collection
        to_delete: List[int] = []
        for tid, tr in self._tracks.items():
            if tr.is_static:
                if (now - tr.last_seen_ts) > 1.50:
                    to_delete.append(tid)
                continue

            # Static FP purge: age_s >= 0.50 and median |ω| < 0.05 rad/s
            if tr.age_s >= self.STATIC_PURGE_AGE_S and len(tr.omega_samples) >= 2:
                med_abs_w = float(np.median([abs(x) for x in tr.omega_samples]))
                if med_abs_w < self.STATIC_PURGE_OMEGA:
                    tr.is_static = True
                    continue

            if tid not in matched_tids:
                missed_s = now - tr.last_seen_ts
                if missed_s <= self.OCCLUSION_CARRY_S:
                    tr.theta = _wrap_angle(tr.theta + self.omega * dt_frame)
                    tr.age_s = max(0.0, now - tr.first_seen_ts)
                    tr.last_xy = _polar_to_xy(tr.theta, tr.rho, center_xy, ring_radii)
                else:
                    to_delete.append(tid)

        for tid in to_delete:
            self._tracks.pop(tid, None)

        # 5) Online regularized ellipse fit once >= 25 moving samples span >= 2.0 rad
        self._fit_ellipse_regularized(s)
        self._last_update_ts = now

        # Build tracked output list (active non-static tracks only)
        out_center = (int(round(self._center_xy[0])), int(round(self._center_xy[1])))
        out_radii = (round(float(self._ring_radii[0]), 2), round(float(self._ring_radii[1]), 2))

        tracked_items: List[Dict[str, Any]] = []
        for tr in self._tracks.values():
            if tr.is_static:
                continue
            missed_s = max(0.0, now - tr.last_seen_ts)
            eff_score = round(tr.last_score * max(0.60, 1.0 - missed_s), 3)
            xy_out = (
                tr.last_xy
                if missed_s <= 1e-6
                else _polar_to_xy(tr.theta, tr.rho, self._center_xy, self._ring_radii)
            )
            tracked_items.append({
                "track_id": tr.track_id,
                "key": tr.best_key,
                "champ_cost": tr.best_cost,
                "xy": xy_out,
                "theta": round(float(tr.theta), 4),
                "rho": round(float(tr.rho), 4),
                "score": eff_score,
            })

        tracked_items.sort(key=lambda d: (-float(d["score"]), int(d["track_id"])))
        return {
            "items": tracked_items,
            "tactician_xy": tac_xy,
            "enemy_tacticians_xy": enemies_xy,
            "center_xy": out_center,
            "ring_radii": out_radii,
            "omega": round(float(self.omega), 4),
            "tactician_speed": round(float(self._v_tactician_ref * s), 2),
        }


class CarouselNavigator:
    """3-Signal Carousel Barrier / Cage State Machine (CAGED_WAIT -> CAGED_PROBE -> FREE_NAV -> PICKED_DONE)."""

    CAGED_WAIT = "CAGED_WAIT"
    CAGED_PROBE = "CAGED_PROBE"
    FREE_NAV = "FREE_NAV"
    PICKED_DONE = "PICKED_DONE"

    R_CAGE_LOCK = 1.12
    R_CAGE_EDGE = 1.24
    R_PROBE_INNER = 1.08
    PROBE_CADENCE_S = 0.18

    def __init__(self) -> None:
        self.reset(stage_num=2, start_ts=0.0, live_players=None)

    @staticmethod
    def _compute_release_wave(stage_num: int, live_players: Optional[List[Any]]) -> int:
        """Compute deterministic Carousel release wave (0..3) from alive lobby HP standings."""
        if stage_num <= 1 or not live_players:
            return 0

        alive_entries: List[Tuple[int, int, int, bool]] = []
        for idx, pl in enumerate(live_players):
            if isinstance(pl, dict):
                alive = bool(pl.get("alive", True))
                hp = int(pl.get("hp", 100) or 0)
                is_me = bool(pl.get("is_me", False))
            else:
                alive = bool(getattr(pl, "alive", True))
                hp = int(getattr(pl, "hp", 100) or 0)
                is_me = bool(getattr(pl, "is_me", False))
            if alive and hp > 0:
                # On exact HP ties, place local player earlier (0 vs 1) so probe never starts late
                alive_entries.append((hp, 0 if is_me else 1, idx, is_me))

        if not alive_entries:
            return 0
        alive_entries.sort(key=lambda t: (t[0], t[1], t[2]))
        for rank_by_hp, entry in enumerate(alive_entries):
            if entry[3]:
                return rank_by_hp // 2
        return 0

    def reset(
        self,
        stage_num: int,
        start_ts: float,
        live_players: Optional[List[Any]] = None,
    ) -> None:
        """Initialize barrier/cage state machine for a new Carousel round."""
        self.stage_num: int = max(1, int(stage_num))
        self.start_ts: float = float(start_ts)
        self.wave: int = self._compute_release_wave(self.stage_num, live_players)
        self.t_rel_est: float = self.start_ts + (
            4.5 if self.stage_num == 1 else (4.8 + 5.0 * float(self.wave))
        )
        self.nav_state: str = self.CAGED_WAIT

        # Spawn / cage tracking
        self._spawn_ang: Optional[float] = None
        self._spawn_r: float = 0.0
        self._peak_r_caged: float = 0.0
        self._prepositioned: bool = False
        self._last_probe_click_ts: float = 0.0
        self._last_click_ts: float = 0.0

        # Barrier energy baseline E_bar0
        self._e_bar_samples: List[float] = []
        self._e_bar0: float = 0.0

        # Re-cage guard (3 stuck clicks at r_norm >= 1.14)
        self._prev_free_tac_xy: Optional[Tuple[int, int]] = None
        self._prev_free_r: float = 0.0
        self._prev_free_ts: float = 0.0
        self._stuck_click_count: int = 0
        self._awaiting_free_move: bool = False

        # Grab / PICKED_DONE latch state
        self._close_grab_ts: float = 0.0
        self._close_grab_track_id: Optional[int] = None
        self._ring_count_at_grab: int = 0
        self._max_ring_count: int = 0
        self._last_locked_seen_ts: float = 0.0
        self._last_tgt_theta: Optional[float] = None

        # Approach-window state for single-frame grab jump latch (Sim1 Finding #7)
        self._approach_track_id: Optional[int] = None
        self._approach_dist: float = float("inf")
        self._approach_ts: float = 0.0
        self._approach_r_norm: float = 0.0
        self._approach_moving_toward: bool = False
        self._prev_locked_track_id: Optional[int] = None
        self._prev_locked_dist: float = float("inf")

    @staticmethod
    def barrier_sample_point(
        tac_xy: Tuple[int, int],
        center_xy: Tuple[int, int],
        ring_radii: Tuple[float, float],
        r_barrier: float = 1.16,
    ) -> Tuple[int, int]:
        """Compute screen coordinate on the inner cage barrier arc directly between Tactician and center."""
        ang, _ = _xy_to_polar((float(tac_xy[0]), float(tac_xy[1])), center_xy, ring_radii)
        return _polar_to_xy(ang, r_barrier, center_xy, ring_radii)

    def record_click(self, now: float, tac_xy: Optional[Tuple[int, int]] = None) -> None:
        """Notify exact click dispatch time for preposition latch (M5) and 8 Hz re-cage stuck tracking (M3)."""
        self._last_click_ts = float(now)
        if self.nav_state == self.CAGED_WAIT:
            # Audit Fix M5: latch _prepositioned only once preposition click is actually dispatched
            self._prepositioned = True
        elif self.nav_state == self.CAGED_PROBE:
            self._last_probe_click_ts = float(now)
        elif self.nav_state == self.FREE_NAV:
            # Audit Fix M3: never overwrite existing _prev_free_ts / _prev_free_tac_xy so 8 Hz clicks cannot starve re-cage guard
            self._awaiting_free_move = True
            if self._prev_free_tac_xy is None:
                self._prev_free_ts = float(now)
                if tac_xy is not None:
                    self._prev_free_tac_xy = (int(tac_xy[0]), int(tac_xy[1]))

    def _make_result(
        self,
        should_click: bool,
        mode_override: Optional[str] = None,
        override_wp: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        return {
            "nav_state": self.nav_state,
            "should_click": bool(should_click),
            "mode_override": mode_override,
            "override_wp": override_wp,
            "wave": int(self.wave),
            "t_rel_est": round(float(self.t_rel_est), 3),
        }

    def update_state(
        self,
        tac_xy: Optional[Tuple[int, int]],
        center_xy: Tuple[int, int],
        ring_radii: Tuple[float, float],
        now: float,
        scale: float,
        tracked_items: List[Dict[str, Any]],
        locked_track_id: Optional[int],
        barrier_energy: Optional[float] = None,
        encounter_zoom_active: bool = False,
        omega: float = -0.33,
    ) -> Dict[str, Any]:
        """Advance Carousel barrier/cage FSM and return click gate + waypoint overrides."""
        s = max(0.35, float(scale or 1.0))

        # Already latched PICKED_DONE for the remainder of this Carousel
        if self.nav_state == self.PICKED_DONE:
            return self._make_result(False, mode_override="done", override_wp=None)

        # Hold all input during Opening Encounter intro camera zoom
        if encounter_zoom_active:
            return self._make_result(False, mode_override="wait_zoom", override_wp=None)

        if tac_xy is None:
            return self._make_result(False, mode_override=None, override_wp=None)

        ang, r_norm = _xy_to_polar((float(tac_xy[0]), float(tac_xy[1])), center_xy, ring_radii)
        ring_count = len(tracked_items or [])
        self._max_ring_count = max(self._max_ring_count, ring_count)

        # Seed spawn geometry & initial cage lock on first valid Tactician observation
        if self._spawn_ang is None:
            self._spawn_ang = ang
            self._spawn_r = r_norm
            self._peak_r_caged = r_norm
            if r_norm < self.R_CAGE_LOCK:
                self.nav_state = self.FREE_NAV
            elif self.stage_num >= 2 and r_norm >= self.R_CAGE_LOCK:
                self.nav_state = self.CAGED_WAIT
            else:
                self.nav_state = self.CAGED_WAIT if now < (self.t_rel_est - 2.0) else self.CAGED_PROBE

        # Locate locked target track (for preposition prediction & PICKED_DONE grab detection)
        locked_item: Optional[Dict[str, Any]] = None
        if locked_track_id is not None:
            for it in (tracked_items or []):
                if it.get("track_id") == locked_track_id:
                    locked_item = it
                    break

        tgt_theta: Optional[float] = self._last_tgt_theta
        if locked_item is not None:
            lxy = locked_item.get("xy")
            if locked_item.get("theta") is not None:
                tgt_theta = float(locked_item["theta"])
            elif lxy is not None:
                tgt_theta, _ = _xy_to_polar((float(lxy[0]), float(lxy[1])), center_xy, ring_radii)
            self._last_tgt_theta = tgt_theta
            # Audit Fix L1: only refresh _last_locked_seen_ts when tracking the same (or unset) grabbed track
            if self._close_grab_track_id is None or locked_track_id == self._close_grab_track_id:
                self._last_locked_seen_ts = now
            if lxy is not None and self.nav_state == self.FREE_NAV:
                dist_tgt = math.hypot(float(tac_xy[0]) - float(lxy[0]), float(tac_xy[1]) - float(lxy[1]))
                # Track approach toward locked target (<= 135*s) for single-frame grab jump latch
                if self._prev_locked_track_id == locked_track_id:
                    is_moving_toward = dist_tgt <= (self._prev_locked_dist + 4.0 * s)
                else:
                    is_moving_toward = True
                if dist_tgt <= 135.0 * s:
                    can_update_approach = (
                        self._approach_track_id is None
                        or locked_track_id == self._approach_track_id
                        or (now - self._approach_ts) > 2.5
                        or any(it.get("track_id") == self._approach_track_id for it in (tracked_items or []))
                    )
                    if can_update_approach:
                        self._approach_track_id = locked_track_id
                        self._approach_dist = dist_tgt
                        self._approach_ts = now
                        self._approach_r_norm = r_norm
                        self._approach_moving_toward = is_moving_toward
                self._prev_locked_track_id = locked_track_id
                self._prev_locked_dist = dist_tgt
                if dist_tgt < 68.0 * s:
                    can_update_grab = (
                        self._close_grab_track_id is None
                        or locked_track_id == self._close_grab_track_id
                        or (now - self._close_grab_ts) > 4.0
                        or any(it.get("track_id") == self._close_grab_track_id for it in (tracked_items or []))
                    )
                    if can_update_grab:
                        self._close_grab_ts = now
                        self._close_grab_track_id = locked_track_id
                        self._last_locked_seen_ts = now
                        self._ring_count_at_grab = max(self._ring_count_at_grab, ring_count)

        # ---- State: CAGED_WAIT or CAGED_PROBE ----
        if self.nav_state in (self.CAGED_WAIT, self.CAGED_PROBE):
            self._peak_r_caged = max(self._peak_r_caged, r_norm)

            # Collect baseline barrier energy E_bar0 while securely caged
            if (
                self.nav_state == self.CAGED_WAIT
                and barrier_energy is not None
                and barrier_energy > 0.0
                and len(self._e_bar_samples) < 5
            ):
                self._e_bar_samples.append(float(barrier_energy))
                self._e_bar0 = float(np.median(self._e_bar_samples))

            # Signal 1 / 2 / 3 instant release to FREE_NAV:
            #   - crossed inside barrier (r_norm < 1.12)
            #   - escaped cage angular arc (|ang - spawn_ang| > 0.42 rad)
            #   - rapid inward breakthrough (Δr >= 0.12 to r_norm < 1.16)
            ang_from_spawn = abs(_wrap_angle(ang - self._spawn_ang))
            inward_breakthrough = (self._peak_r_caged - r_norm) >= 0.12 and r_norm < 1.16
            if r_norm < self.R_CAGE_LOCK or ang_from_spawn > 0.42 or inward_breakthrough:
                self.nav_state = self.FREE_NAV
                self._stuck_click_count = 0
                self._awaiting_free_move = False
                self._prev_free_tac_xy = (int(tac_xy[0]), int(tac_xy[1]))
                self._prev_free_r = r_norm
                self._prev_free_ts = now
                return self._make_result(True, mode_override=None, override_wp=None)

            # Check transition CAGED_WAIT -> CAGED_PROBE (timer window OR barrier energy drop < 0.65 * E_bar0)
            time_probe_ready = now >= (self.t_rel_est - 2.0)
            energy_dropped = (
                barrier_energy is not None
                and self._e_bar0 > 1e-6
                and float(barrier_energy) < (0.65 * self._e_bar0)
            )
            if self.nav_state == self.CAGED_WAIT and (time_probe_ready or energy_dropped):
                self.nav_state = self.CAGED_PROBE

            # Compute predicted release angle of target clamped to cage front-edge arc
            dt_rel = max(0.0, self.t_rel_est - now)
            pred_ang = _wrap_angle(tgt_theta + float(omega) * dt_rel) if tgt_theta is not None else self._spawn_ang
            delta_pred = _wrap_angle(pred_ang - self._spawn_ang)

            if self.nav_state == self.CAGED_WAIT:
                aim_ang = _wrap_angle(self._spawn_ang + max(-0.22, min(0.22, delta_pred)))
                prepos_wp = _polar_to_xy(aim_ang, self.R_CAGE_EDGE, center_xy, ring_radii)
                dist_pre = math.hypot(float(tac_xy[0]) - prepos_wp[0], float(tac_xy[1]) - prepos_wp[1])
                if not self._prepositioned and dist_pre > 18.0 * s:
                    # Audit Fix M5: do NOT latch _prepositioned here; latch in record_click() or when dist_pre <= 18*s
                    return self._make_result(True, mode_override="preposition", override_wp=prepos_wp)
                if dist_pre <= 18.0 * s:
                    self._prepositioned = True
                return self._make_result(False, mode_override="caged_wait", override_wp=prepos_wp)

            # State: CAGED_PROBE (0.18s probe cadence at R_PROBE_INNER=1.08 outside rho=1.0 ring;
            # offset probe_ang away from any passing pedestal within +-0.28 rad of the straight-in ray!)
            probe_ang = _wrap_angle(self._spawn_ang + max(-0.26, min(0.26, delta_pred)))
            ped_angles: List[float] = []
            for it in (tracked_items or []):
                if it.get("theta") is not None:
                    ped_angles.append(float(it["theta"]))
                elif it.get("xy") is not None:
                    th_p, _ = _xy_to_polar((float(it["xy"][0]), float(it["xy"][1])), center_xy, ring_radii)
                    ped_angles.append(th_p)
            if ped_angles:
                def _min_ped_clear(ang_c: float) -> float:
                    return min(abs(_wrap_angle(th_p - ang_c)) for th_p in ped_angles)

                if _min_ped_clear(probe_ang) < 0.28:
                    nearest_ped = min(ped_angles, key=lambda th_p: abs(_wrap_angle(th_p - probe_ang)))
                    # Search candidate angles within cage exit arc around spawn_ang; prefer >= 0.30 rad clearance
                    # (0.02 rad margin for integer pixel rounding) closest to desired probe_ang, tie-breaking
                    # toward the trailing side of ring rotation omega.
                    cand_offs = [step_i * 0.04 for step_i in range(-11, 12)]
                    exact_cands = [
                        _wrap_angle(nearest_ped + 0.31),
                        _wrap_angle(nearest_ped - 0.31),
                    ]
                    all_cands = [_wrap_angle(self._spawn_ang + off) for off in cand_offs]
                    for ec in exact_cands:
                        if abs(_wrap_angle(ec - self._spawn_ang)) <= 0.46:
                            all_cands.append(ec)

                    clear_cands: List[Tuple[float, float, float]] = []
                    fallback_28_cands: List[Tuple[float, float, float]] = []
                    best_fallback_ang = probe_ang
                    best_fallback_cl = -1.0
                    for c_ang in all_cands:
                        cl = _min_ped_clear(c_ang)
                        if cl > best_fallback_cl:
                            best_fallback_cl = cl
                            best_fallback_ang = c_ang
                        if cl >= 0.28:
                            dev = abs(_wrap_angle(c_ang - probe_ang))
                            # Trailing side bonus: stepping behind a moving pedestal widens separation over dt
                            side_prod = _wrap_angle(c_ang - nearest_ped) * float(omega)
                            trailing_pen = 0.0 if side_prod < 0.0 else 0.03
                            entry = (dev + trailing_pen, -cl, c_ang)
                            if cl >= 0.30:
                                clear_cands.append(entry)
                            else:
                                fallback_28_cands.append(entry)

                    if clear_cands:
                        clear_cands.sort(key=lambda t: (t[0], t[1]))
                        probe_ang = clear_cands[0][2]
                    elif fallback_28_cands:
                        fallback_28_cands.sort(key=lambda t: (t[0], t[1]))
                        probe_ang = fallback_28_cands[0][2]
                    else:
                        probe_ang = best_fallback_ang

            probe_wp = _polar_to_xy(probe_ang, self.R_PROBE_INNER, center_xy, ring_radii)
            if (now - self._last_probe_click_ts) >= self.PROBE_CADENCE_S:
                return self._make_result(True, mode_override="probe", override_wp=probe_wp)
            return self._make_result(False, mode_override="probe_wait", override_wp=probe_wp)

        # ---- State: FREE_NAV ----
        # 1a) PICKED_DONE Latch: grab brought dist < 68*s AND (locked target disappeared OR attached outward r_norm > 1.22 while ring count drops)
        if self._close_grab_ts > 0.0 and (now - self._close_grab_ts) <= 4.0 and self._close_grab_track_id is not None:
            grabbed_still_present = any(
                it.get("track_id") == self._close_grab_track_id for it in (tracked_items or [])
            )
            ring_dropped = ring_count < max(self._ring_count_at_grab, self._max_ring_count)
            target_disappeared = (not grabbed_still_present) and (
                ring_dropped or (now - self._last_locked_seen_ts) >= 0.45
            )
            attached_outward = (r_norm > 1.22) and ring_dropped
            if target_disappeared or attached_outward:
                self.nav_state = self.PICKED_DONE
                return self._make_result(False, mode_override="done", override_wp=None)

        # 1b) Single-frame grab jump latch (Sim1 Finding #7):
        # Locked target disappears within 1 frame while Tactician was approaching it (prev_dist <= 135*s)
        # and suddenly jumps outward (r_norm > 1.18) -> latch PICKED_DONE instead of reverting to CAGED_PROBE.
        if (
            self._approach_track_id is not None
            and self._approach_ts > 0.0
            and (now - self._approach_ts) <= 2.0
            and self._approach_dist <= 135.0 * s
            and self._approach_moving_toward
            and r_norm > 1.18
        ):
            approached_still_present = any(
                it.get("track_id") == self._approach_track_id for it in (tracked_items or [])
            )
            jumped_outward = (r_norm - self._approach_r_norm) >= 0.06 or self._approach_r_norm <= 1.16
            if (not approached_still_present) and jumped_outward:
                self.nav_state = self.PICKED_DONE
                return self._make_result(False, mode_override="done", override_wp=None)

        # 2) Re-cage guard: 3 consecutive stuck clicks at r_norm >= 1.14 (Audit Fix M3: >= 0.05s window evaluated before updating baseline)
        evaluated_free_step = False
        if r_norm >= 1.14:
            if (
                self._awaiting_free_move
                and self._prev_free_tac_xy is not None
                and (now - self._prev_free_ts) >= 0.05
            ):
                evaluated_free_step = True
                moved_px = math.hypot(
                    float(tac_xy[0]) - self._prev_free_tac_xy[0],
                    float(tac_xy[1]) - self._prev_free_tac_xy[1],
                )
                dr_inward = self._prev_free_r - r_norm
                if moved_px < 10.0 * s and dr_inward < 0.03:
                    self._stuck_click_count += 1
                else:
                    self._stuck_click_count = 0

            if self._stuck_click_count >= 3:
                self.nav_state = self.CAGED_PROBE
                self._stuck_click_count = 0
                self._awaiting_free_move = False
                self._peak_r_caged = r_norm
                self._last_probe_click_ts = now
                return self._make_result(False, mode_override="recaged", override_wp=None)
        else:
            self._stuck_click_count = 0

        if (
            self._prev_free_tac_xy is None
            or r_norm < 1.14
            or evaluated_free_step
            or not self._awaiting_free_move
        ):
            self._prev_free_tac_xy = (int(tac_xy[0]), int(tac_xy[1]))
            self._prev_free_r = r_norm
            self._prev_free_ts = now
        self._awaiting_free_move = True
        return self._make_result(True, mode_override=None, override_wp=None)
