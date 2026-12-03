"""
kit_roles.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 2: AthleteRoleTeamClassifier (gsr_pipeline/athlete_roles.py)
with the step-2 fixes as options, kept outside the pipeline until adopted.

  R          count rule: a minor colour cluster with more than R people per frame (fit window) is not officials;
             it joins the nearest team. None = off.
  l_weight   weight of Lab L in the colour distance.
  per_track  a track's colour is decided once, from the median descriptor of its boxes.
  assign_l_weight  weight of L when the count rule picks the nearest team for a minor cluster (None = l_weight).
             Lets clustering keep L (white vs black kits stay apart) while a sun / shade piece of a kit joins its team
             by hue.
  split_ref  referee recovery: before a count-rule cluster joins a team, split its fit members in two in full Lab
             (black officials vs shaded kit differ mostly in L); a part with <= split_ref people per frame stays
             minor (official / keeper), the other part joins the nearest team. None = off.

predict returns (role, team) per box: role in player / goalkeeper / referee / other, team "a" / "b" / None
(a = the lower mean x in the fit window, as today).
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from gsr_pipeline.athlete_roles import AthleteRoleTeamClassifier


class KitRoles:
    def __init__(self, cfg: dict, R=None, l_weight=0.5, per_track=False, split_ref=None, assign_l_weight=None):
        self.clf = AthleteRoleTeamClassifier(**{**cfg, "l_weight": l_weight})
        self.l_weight = l_weight
        self.assign_w = np.array([l_weight if assign_l_weight is None else assign_l_weight, 1.0, 1.0])
        self.R, self.per_track, self.split_ref = R, per_track, split_ref

    def fit(self, desc, xy, pos):
        c = self.clf.fit(desc, xy, list(pos))
        self.ids = list(c._centers)
        self.C = np.array([c._centers[i] for i in self.ids])
        self.team_of = {cl: t for t, cl in c._team_cluster.items()}
        self.sub = {}                           # cluster -> (full-Lab sub-centres (2, 3), [team or None] * 2)
        if self.R is None:
            return self
        n_frames = len(set(pos))
        near = self._nearest(desc)
        tc = {t: c._centers[cl] for t, cl in c._team_cluster.items()}
        raw = lambda v: np.asarray(v, float) / np.array([self.l_weight or 1.0, 1.0, 1.0])  # noqa: E731
        tc_assign = {t: raw(v) * self.assign_w for t, v in tc.items()}
        for cl in self.ids:
            m = near == cl
            if cl in self.team_of or m.sum() / n_frames <= self.R:
                continue
            nearest_team = min(tc_assign, key=lambda t: np.linalg.norm(raw(c._centers[cl]) * self.assign_w - tc_assign[t]))
            if self.split_ref is None or m.sum() < 4:
                self.team_of[cl] = nearest_team
                continue
            km = KMeans(2, n_init=10, random_state=0).fit(np.asarray(desc, float)[m])
            sizes = np.bincount(km.labels_, minlength=2) / n_frames
            w = c._weight(km.cluster_centers_)
            dist = [min(np.linalg.norm(w[k] - tc[t]) for t in tc) for k in range(2)]
            far = int(np.argmax(dist))
            teams = [nearest_team, nearest_team]
            if sizes[far] <= self.split_ref:
                teams[far] = None                # stays minor: official or keeper
            self.sub[cl] = (km.cluster_centers_, teams)
        return self

    def _nearest(self, desc):
        d = np.linalg.norm(self.clf._weight(desc)[:, None] - self.C[None], axis=2)
        return np.array([self.ids[i] for i in np.argmin(d, 1)])

    def _team(self, cl, d):
        """Team of a box (or track median) d in cluster cl, or None for a minor colour."""
        if cl in self.sub:
            centres, teams = self.sub[cl]
            return teams[int(np.argmin(np.linalg.norm(centres - d, axis=1)))]
        return self.team_of.get(cl)

    def predict(self, desc, xy, tracks=None):
        desc = np.asarray(desc, float)
        cl = self._nearest(desc)
        team = [self._team(c, d) for c, d in zip(cl, desc)]
        if self.per_track and tracks is not None:
            tracks = np.asarray(tracks, dtype=object)
            for t in set(tracks.tolist()):
                m = np.flatnonzero(tracks == t)
                med = np.median(desc[m], axis=0)
                tt = self._team(self._nearest(med[None])[0], med)
                for i in m:
                    team[i] = tt
        c, out = self.clf, []
        for t, (x, y) in zip(team, np.asarray(xy, float)):
            if abs(x) > c.offpitch_x or abs(y) > c.offpitch_y:
                out.append(("other", None))
            elif t is not None:
                out.append(("player", t))
            elif c.half_length - abs(x) < c.gk_zone_m:
                out.append(("goalkeeper", "a" if x < 0 else "b"))
            else:
                out.append(("referee", None))
        return out


class KitRolesFallback:
    """KitRoles fitted without lightness, unless a team cluster holds more than `team_max` people per frame (two
    kits of similar hue merged into one team): then the same fixes with lightness kept (`fallback_l_weight`)."""

    def __init__(self, cfg: dict, team_max=11.0, fallback_l_weight=0.5, **kw):
        self.cfg, self.team_max, self.fb, self.kw = cfg, team_max, fallback_l_weight, kw
        self.used_fallback = False

    def fit(self, desc, xy, pos):
        kr = KitRoles(self.cfg, **{**self.kw, "l_weight": 0.0}).fit(desc, xy, pos)
        n_frames = len(set(pos))
        near = kr._nearest(desc)
        team_size = max((near == cl).sum() for cl in kr.clf._team_cluster.values()) / n_frames
        if team_size > self.team_max:
            kr = KitRoles(self.cfg, **{**self.kw, "l_weight": self.fb}).fit(desc, xy, pos)
            self.used_fallback = True
        self.kr = kr
        return self

    def predict(self, desc, xy, tracks=None):
        return self.kr.predict(desc, xy, tracks)
