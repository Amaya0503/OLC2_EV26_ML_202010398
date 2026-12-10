from __future__ import annotations

import json
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

MAZE_PATH = Path(__file__).parent / "assets" / "maze_layouts.json"
H, W = 13, 15
FANTASMAS = ["Blinky", "Pinky", "Inky", "Clyde"]
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))

GRUPOS = {
    "progreso": ["turno", "vidas", "puntuacion", "comida_restante", "pildoras_restantes", "prop_comida_restante"],
    "poder": ["tiempo_poder", "poder_activo"],
    "contexto_num": ["prob_mov_fantasma", "agresividad"],
    "contexto_cat": ["mapa_id", "estrategia", "direccion"],
    "posicion": ["pacman_x", "pacman_y", "movimientos_validos", "vecinos_libres"],
    "recursos": ["dist_comida", "dist_comida_sin_recurso", "dist_pildora", "dist_pildora_sin_recurso"],
    "manhattan": [f"dist_manhattan_{g}" for g in FANTASMAS] + ["dist_manhattan_min"],
    "bfs": [f"dist_bfs_{g}" for g in FANTASMAS]
           + ["dist_bfs_min", "dist_bfs_amenaza_min", "n_amenazas_2", "n_amenazas_3", "desvio_camino_medio"],
    "indicadores": ["sin_amenazas", "pos_pacman_invalida"],
    "pos_fantasmas": [f"ghost_{a}_{g}" for g in FANTASMAS for a in ("x", "y")],
}
CATEGORICAS = GRUPOS["contexto_cat"]
TODAS = [c for cols in GRUPOS.values() for c in cols]


def _bfs_all(g: np.ndarray) -> np.ndarray:
    """Matriz de distancias de camino mínimo (BFS) entre todas las celdas transitables."""
    n = H * W
    D = np.full((n, n), -1, dtype=np.int16)
    for sy in range(H):
        for sx in range(W):
            if not g[sy, sx]:
                continue
            s = sy * W + sx
            D[s, s] = 0
            q = deque([(sx, sy)])
            while q:
                cx, cy = q.popleft()
                d = D[s, cy * W + cx]
                for dx, dy in DIRS:
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < W and 0 <= ny < H and g[ny, nx] and D[s, ny * W + nx] < 0:
                        D[s, ny * W + nx] = d + 1
                        q.append((nx, ny))
    return D


@lru_cache(maxsize=1)
def _mapas():
    with open(MAZE_PATH, encoding="utf-8") as f:
        data = json.load(f)["mapas"]
    walk, dist, food0 = {}, {}, {}
    for m in data:
        g = np.array([[c != "#" for c in fila] for fila in m["filas"]])
        walk[m["mapa_id"]] = g
        dist[m["mapa_id"]] = _bfs_all(g)
        ocup = ({tuple(m["inicio_pacman"])} | {tuple(v) for v in m["inicio_fantasmas"].values()}
                | {tuple(p) for p in m["pildoras"]})
        food0[m["mapa_id"]] = int(g.sum()) - len(ocup)
    sin_amenaza = int(max(D.max() for D in dist.values())) + 1
    return walk, dist, food0, sin_amenaza


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(float)


def _celda_ok(mapa: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """True si (x, y) es entero, está en rango y es transitable en su mapa."""
    walk = _mapas()[0]
    ok = np.zeros(len(mapa), dtype=bool)
    for m, g in walk.items():
        sel = (mapa == m) & ~np.isnan(x) & ~np.isnan(y)
        xi, yi = x[sel], y[sel]
        inr = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H) & (xi % 1 == 0) & (yi % 1 == 0)
        r = np.zeros(sel.sum(), dtype=bool)
        r[inr] = g[yi[inr].astype(int), xi[inr].astype(int)]
        ok[sel] = r
    return ok


def _cat(s: pd.Series, modo: str) -> pd.Series:
    t = s.astype(str).str.strip()
    t = t.str.upper() if modo == "upper" else t.str.lower()
    return t.where(s.notna(), np.nan)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula las features de un estado por fila. Determinista y sin ajuste."""
    walk, dist, food0, sin_amenaza = _mapas()
    n = len(df)
    mapa = df["mapa_id"].astype(str).str.strip().str.upper().to_numpy()
    px, py = _num(df, "pacman_x"), _num(df, "pacman_y")
    pos_ok = _celda_ok(mapa, px, py)
    px, py = np.where(pos_ok, px, np.nan), np.where(pos_ok, py, np.nan)
    poder = _num(df, "poder_activo")

    bfs = np.full((n, 4), np.nan)
    man = np.full((n, 4), np.nan)
    gxs = np.full((n, 4), np.nan)
    gys = np.full((n, 4), np.nan)
    normal = np.zeros((n, 4), dtype=bool)
    for j, g in enumerate(FANTASMAS):
        gx, gy = _num(df, f"ghost_x_{g}"), _num(df, f"ghost_y_{g}")
        gok = _celda_ok(mapa, gx, gy)
        gxs[gok, j], gys[gok, j] = gx[gok], gy[gok]
        ok = pos_ok & gok
        man[ok, j] = np.abs(px[ok] - gx[ok]) + np.abs(py[ok] - gy[ok])
        for m, D in dist.items():
            sel = ok & (mapa == m)
            bfs[sel, j] = D[py[sel].astype(int) * W + px[sel].astype(int),
                            gy[sel].astype(int) * W + gx[sel].astype(int)]
        col = f"estado_fantasma_{g}"
        if col in df.columns:
            e = df[col].astype(str).str.strip().str.lower().to_numpy()
            vul = np.where(np.isin(e, ["normal", "vulnerable"]), e == "vulnerable", poder == 1)
        else:
            vul = poder == 1          # sin estado individual: se usa el poder global
        normal[:, j] = ~vul

    def _min(a):
        r = np.where(np.isnan(a), np.inf, a).min(axis=1)
        return np.where(np.isfinite(r), r, np.nan)

    n_known = (~np.isnan(bfs)).sum(axis=1)
    b_t = np.where(normal & ~np.isnan(bfs), bfs, np.inf)             # solo amenazas normales
    sin_amen = pos_ok & (normal.sum(axis=1) == 0)
    amen_min = np.where(sin_amen, sin_amenaza, np.where(np.isfinite(b_t.min(axis=1)), b_t.min(axis=1), np.nan))
    n2 = np.where(pos_ok, (b_t <= 2).sum(axis=1), np.nan)
    n3 = np.where(pos_ok, (b_t <= 3).sum(axis=1), np.nan)
    desvio = np.where(n_known > 0, np.nansum(bfs - man, axis=1) / np.maximum(n_known, 1), np.nan)

    # vecinos transitables (mapa) y libres de fantasmas normales
    walk_n = np.zeros((n, 4), dtype=bool)
    for m, g in walk.items():
        sel = pos_ok & (mapa == m)
        for k, (dx, dy) in enumerate(DIRS):
            nx, ny = px[sel] + dx, py[sel] + dy
            inb = (nx >= 0) & (nx < W) & (ny >= 0) & (ny < H)
            r = np.zeros(sel.sum(), dtype=bool)
            r[inb] = g[ny[inb].astype(int), nx[inb].astype(int)]
            walk_n[sel, k] = r
    occ = np.zeros((n, 4), dtype=bool)
    for k, (dx, dy) in enumerate(DIRS):
        for j in range(4):
            occ[:, k] |= normal[:, j] & (gxs[:, j] == px + dx) & (gys[:, j] == py + dy)
    mov_val = np.where(pos_ok, walk_n.sum(axis=1), np.nan)
    libres = np.where(pos_ok, (walk_n & ~occ).sum(axis=1), np.nan)

    # recursos: -1 significa "no queda recurso"; se codifica con indicador aparte
    com, pil = _num(df, "comida_restante"), _num(df, "pildoras_restantes")
    dc, dp = _num(df, "dist_comida"), _num(df, "dist_pildora")
    sin_com, sin_pil = (dc == -1) | (com == 0), (dp == -1) | (pil == 0)
    dc_out = np.where(sin_com | (dc < 0), np.nan, dc)
    dp_out = np.where(sin_pil | (dp < 0), np.nan, dp)
    inicial = pd.Series(mapa).map(food0).to_numpy(float)

    out = {
        "turno": _num(df, "turno"), "vidas": _num(df, "vidas"), "puntuacion": _num(df, "puntuacion"),
        "comida_restante": com, "pildoras_restantes": pil, "prop_comida_restante": com / inicial,
        "tiempo_poder": _num(df, "tiempo_poder"), "poder_activo": poder,
        "prob_mov_fantasma": _num(df, "prob_mov_fantasma"), "agresividad": _num(df, "agresividad"),
        "pacman_x": px, "pacman_y": py, "movimientos_validos": mov_val, "vecinos_libres": libres,
        "dist_comida": dc_out, "dist_comida_sin_recurso": sin_com.astype(int),
        "dist_pildora": dp_out, "dist_pildora_sin_recurso": sin_pil.astype(int),
        "dist_manhattan_min": _min(man), "dist_bfs_min": _min(bfs),
        "dist_bfs_amenaza_min": amen_min, "n_amenazas_2": n2, "n_amenazas_3": n3,
        "desvio_camino_medio": desvio,
        "sin_amenazas": sin_amen.astype(int), "pos_pacman_invalida": (~pos_ok).astype(int),
    }
    for j, g in enumerate(FANTASMAS):
        out[f"dist_manhattan_{g}"], out[f"dist_bfs_{g}"] = man[:, j], bfs[:, j]
        out[f"ghost_x_{g}"], out[f"ghost_y_{g}"] = gxs[:, j], gys[:, j]
    F = pd.DataFrame(out, index=df.index)
    F["mapa_id"] = pd.Series(np.where(np.isin(mapa, list(walk)), mapa, np.nan), index=df.index, dtype=object)
    F["estrategia"] = _cat(df["estrategia"], "lower") if "estrategia" in df else np.nan
    F["direccion"] = _cat(df["direccion"], "upper") if "direccion" in df else np.nan
    return F[TODAS]


def _autotest() -> None:
    """Validación contra los valores ya calculados en train.csv (cuadernos 2 y 5b)."""
    df = pd.read_csv(Path(__file__).parents[1] / "data" / "processed" / "train.csv", encoding="utf-8")
    F = build_features(df)
    sin_amenaza = _mapas()[3]

    assert len(F) == len(df) and F.index.equals(df.index) and list(F.columns) == TODAS
    assert not np.isinf(F.select_dtypes("number").to_numpy()).any()
    f = lambda s: s.fillna(-999).to_numpy()
    for g in FANTASMAS:
        assert np.allclose(f(F[f"dist_bfs_{g}"]), f(df[f"dist_bfs_{g}"])), f"BFS {g}"
        assert np.allclose(f(F[f"dist_manhattan_{g}"]), f(df[f"dist_manhattan_{g}"])), f"Manhattan {g}"
    assert np.allclose(f(F["dist_bfs_min"]), f(df["dist_bfs_fantasma_mas_cercano"]))
    assert np.allclose(f(F["dist_manhattan_min"]), f(df["dist_manhattan_fantasma_mas_cercano"]))
    assert np.allclose(f(F["movimientos_validos"]), f(df["movimientos_validos"]))
    prev = df["dist_bfs_amenaza_mas_cercana"].notna()
    assert np.allclose(F.loc[prev, "dist_bfs_amenaza_min"], df.loc[prev, "dist_bfs_amenaza_mas_cercana"])
    val = F["pos_pacman_invalida"] == 0
    assert np.allclose(F.loc[val, "n_amenazas_3"], df.loc[val, "fantasmas_amenaza_cerca"])
    assert (F["pos_pacman_invalida"] == df["pacman_x"].isna().astype(int)).all()
    assert (F.loc[F["sin_amenazas"] == 1, "dist_bfs_amenaza_min"] == sin_amenaza).all()
    assert (F["n_amenazas_2"].dropna() <= F["n_amenazas_3"].dropna()).all()
    assert (F["vecinos_libres"].dropna() <= F["movimientos_validos"].dropna()).all()
    assert F["prop_comida_restante"].dropna().between(0, 1).all()
    assert (F["dist_bfs_min"].dropna() >= F["dist_manhattan_min"].dropna()).all()
    assert (F.loc[F["pos_pacman_invalida"] == 1, ["dist_bfs_min", "vecinos_libres", "n_amenazas_3"]].isna().all().all())
    
    # misma transformación en lote y fila a fila (consistencia con la inferencia)
    muestra = df.sample(300, random_state=0)
    lote = build_features(muestra)
    una = pd.concat([build_features(muestra.iloc[[i]]) for i in range(30)])
    pd.testing.assert_frame_equal(lote.iloc[:30], una, check_dtype=False)

    print("Features:", F.shape, "| SIN_AMENAZA =", sin_amenaza)
    print("Nulos por feature (solo > 0):")
    print(F.isna().sum()[F.isna().sum() > 0].sort_values(ascending=False).to_string())
    print("Indicadores:", F[["sin_amenazas", "pos_pacman_invalida", "dist_comida_sin_recurso",
                             "dist_pildora_sin_recurso"]].sum().to_dict())
    print("features.py OK")


if __name__ == "__main__":
    _autotest()