from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import FANTASMAS, DIRS, H, W, _celda_ok, _mapas

ARCHIVOS = {"games": "games.csv", "pacman_states": "pacman_states.csv",
            "ghost_states": "ghost_states.csv", "game_events": "game_events.csv"}
DIREC = ["N", "S", "O", "E"]
ESTRATEGIAS = {"aleatorio", "recolector", "evasivo", "hibrido"}
ESTADOS = {"normal": "normal", "nomral": "normal", "vulnerable": "vulnerable", "vulnreable": "vulnerable"}
PODER = {"0": 0.0, "1": 1.0, "0.0": 0.0, "1.0": 1.0, "no": 0.0, "sí": 1.0, "si": 1.0}
DOMINIOS = {"turno": (0, 179), "vidas": (1, 3), "puntuacion": (0, 10_000), "pildoras_restantes": (0, 4),
            "tiempo_poder": (0, 13), "movimientos_validos": (1, 4)}


def cargar_crudos(raw_dir) -> dict[str, pd.DataFrame]:
    """Lee los CSV UTF-8 tal cual (nunca se modifican los originales)."""
    raw_dir = Path(raw_dir)
    return {k: pd.read_csv(raw_dir / v, encoding="utf-8") for k, v in ARCHIVOS.items()
            if (raw_dir / v).exists()}


def _num(s: pd.Series) -> pd.Series:
    """Número estricto; si hay texto con unidades ('6 bloques') extrae el primer entero."""
    est = pd.to_numeric(s, errors="coerce")
    ext = pd.to_numeric(s.astype(str).str.strip().str.extract(r"(-?\d+)", expand=False), errors="coerce")
    return est.fillna(ext)


def _txt(s: pd.Series, modo: str) -> pd.Series:
    t = s.astype(str).str.strip()
    t = {"lower": t.str.lower(), "upper": t.str.upper(), "cap": t.str.capitalize()}[modo]
    return t.where(s.notna(), np.nan)


def _fuera_a_nan(s: pd.Series, lo: float, hi: float) -> pd.Series:
    return s.where(s.isna() | s.between(lo, hi))


def _limpiar_games(g: pd.DataFrame) -> pd.DataFrame:
    g = g.drop_duplicates().copy()
    out = pd.DataFrame({"partida_id": _num(g["partida_id"])})
    est = _txt(g["estrategia"], "lower")
    out["estrategia"] = est.where(est.isin(ESTRATEGIAS), np.nan)
    p = _num(g["prob_mov_fantasma"]); out["prob_mov_fantasma"] = p.where(p.isin([0.5, 0.7, 0.9]), np.nan)
    a = _num(g["agresividad"]); out["agresividad"] = a.where(a.isin([0.55, 0.75, 0.95]), np.nan)
    return out.drop_duplicates("partida_id")


def _limpiar_pac(p: pd.DataFrame) -> pd.DataFrame:
    walk, _, food0, _ = _mapas()
    p = p.drop_duplicates().copy()
    out = pd.DataFrame(index=p.index)
    for c in ["partida_id", "turno", "pacman_x", "pacman_y", "vidas", "puntuacion", "comida_restante",
              "pildoras_restantes", "tiempo_poder", "dist_comida", "dist_pildora", "movimientos_validos"]:
        out[c] = _num(p[c]) if c in p else np.nan
    out["mapa_id"] = _txt(p["mapa_id"], "upper")
    d = _txt(p["direccion"], "upper") if "direccion" in p else pd.Series(np.nan, index=p.index)
    out["direccion"] = d.where(d.isin(DIREC), np.nan)
    pw = p["poder_activo"].astype(str).str.strip().str.lower().map(PODER) if "poder_activo" in p else np.nan
    out["poder_activo"] = pw
    if "pierde_vida" in p:
        y = _num(p["pierde_vida"]); out["pierde_vida"] = y.where(y.isin([0, 1]), np.nan)
    ok = _celda_ok(out["mapa_id"].astype(str).to_numpy(), out["pacman_x"].to_numpy(float),
                   out["pacman_y"].to_numpy(float))
    out.loc[~ok, ["pacman_x", "pacman_y"]] = np.nan
    for c, (lo, hi) in {**DOMINIOS, "comida_restante": (0, max(food0.values()))}.items():
        out[c] = _fuera_a_nan(out[c], lo, hi)
    for c in ["dist_comida", "dist_pildora"]:                 # -1 es válido ("no queda recurso")
        out[c] = out[c].where(out[c].isna() | (out[c] >= 0) | (out[c] == -1), np.nan)
    return out.drop_duplicates(["partida_id", "turno"]).reset_index(drop=True)


def _limpiar_ghosts(gh: pd.DataFrame, pac: pd.DataFrame) -> pd.DataFrame:
    gh = gh.drop_duplicates().copy()
    o = pd.DataFrame({"partida_id": _num(gh["partida_id"]), "turno": _num(gh["turno"]),
                      "fantasma": _txt(gh["fantasma"], "cap"),
                      "ghost_x": _num(gh["ghost_x"]), "ghost_y": _num(gh["ghost_y"])})
    d = _txt(gh["direccion_fantasma"], "upper"); o["direccion_fantasma"] = d.where(d.isin(DIREC), np.nan)
    o["estado_fantasma"] = gh["estado_fantasma"].astype(str).str.strip().str.lower().map(ESTADOS)
    o = o[o["fantasma"].isin(FANTASMAS)]
    o = o.merge(pac[["partida_id", "turno", "mapa_id"]], on=["partida_id", "turno"], how="left")
    ok = _celda_ok(o["mapa_id"].astype(str).to_numpy(), o["ghost_x"].to_numpy(float), o["ghost_y"].to_numpy(float))
    o.loc[~ok, ["ghost_x", "ghost_y"]] = np.nan
    wide = o.pivot_table(index=["partida_id", "turno"], columns="fantasma", aggfunc="first",
                         values=["ghost_x", "ghost_y", "direccion_fantasma", "estado_fantasma"])
    wide.columns = [f"{campo}_{g}" for campo, g in wide.columns]
    return wide.reset_index()


def _acumulados(ev: pd.DataFrame, df: pd.DataFrame) -> dict[str, pd.Series]:
    """Eventos acumulados con turno_evento <= turno (nunca eventos posteriores)."""
    ev = ev.drop_duplicates()
    e0 = pd.DataFrame({"partida_id": _num(ev["partida_id"]).astype("float64"),
                       "turno_evento": _num(ev["turno_evento"]).astype("float64"),
                       "evento": ev["evento"].astype(str).str.strip().str.lower()}).dropna(
        subset=["partida_id", "turno_evento"])
    L = df[["partida_id", "turno"]].astype("float64").reset_index().sort_values("turno")
    res = {}
    for tipo in ["muerte", "comida", "poder", "fantasma_comido"]:
        e = e0[e0["evento"] == tipo].groupby(["partida_id", "turno_evento"], as_index=False).size()
        e["acum"] = e.groupby("partida_id")["size"].cumsum()
        e = e.sort_values("turno_evento")[["partida_id", "turno_evento", "acum"]]
        M = pd.merge_asof(L, e, left_on="turno", right_on="turno_evento", by="partida_id", direction="backward")
        res[tipo] = M.set_index("index")["acum"].reindex(df.index).fillna(0)
    return res


def _vecinos_mapa(df: pd.DataFrame) -> np.ndarray:
    walk = _mapas()[0]
    mv = np.full(len(df), np.nan)
    for m, g in walk.items():
        p = np.pad(g.astype(int), 1)
        nei = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
        sel = ((df["mapa_id"] == m) & df["pacman_x"].notna() & df["pacman_y"].notna()).to_numpy()
        mv[sel] = nei[df.loc[sel, "pacman_y"].to_numpy().astype(int), df.loc[sel, "pacman_x"].to_numpy().astype(int)]
    return mv


def limpiar(raw: dict[str, pd.DataFrame], modo: str = "ampliada") -> pd.DataFrame:
    assert modo in ("basica", "ampliada"), "modo debe ser 'basica' o 'ampliada'"
    food0 = _mapas()[2]
    pac = _limpiar_pac(raw["pacman_states"])
    df = pac.copy()
    if "games" in raw:
        df = df.merge(_limpiar_games(raw["games"]), on="partida_id", how="left")
    else:
        for c in ["estrategia", "prob_mov_fantasma", "agresividad"]:
            df[c] = np.nan
    if "ghost_states" in raw:
        df = df.merge(_limpiar_ghosts(raw["ghost_states"], pac), on=["partida_id", "turno"], how="left")
    if modo == "ampliada":
        if "game_events" in raw:
            a = _acumulados(raw["game_events"], df)
            rec = {"vidas": 3 - a["muerte"], "puntuacion": 10 * a["comida"] + 50 * a["poder"] + 200 * a["fantasma_comido"],
                   "comida_restante": df["mapa_id"].map(food0) - a["comida"], "pildoras_restantes": 4 - a["poder"]}
            for c, v in rec.items():
                df[c] = df[c].fillna(v)
        df["movimientos_validos"] = _vecinos_mapa(df)
    return df.sort_values(["partida_id", "turno"]).reset_index(drop=True)


def _autotest() -> None:
    """Valida contra el CSV ya generado por los cuadernos 1 y 2 y los conteos conocidos."""
    root = Path(__file__).parents[1]
    raw = cargar_crudos(root / "GhostPredict_Estudiantes")
    ref = pd.read_csv(root / "data" / "processed" / "estados_enriquecidos_con_split.csv", encoding="utf-8")
    ref = ref.sort_values(["partida_id", "turno"]).reset_index(drop=True)

    amp, bas = limpiar(raw, "ampliada"), limpiar(raw, "basica")
    assert len(amp) == len(bas) == len(ref) == 138234
    assert (amp[["partida_id", "turno"]].to_numpy() == ref[["partida_id", "turno"]].to_numpy()).all()
    assert amp.duplicated(["partida_id", "turno"]).sum() == 0

    comunes = [c for c in amp.columns if c in ref.columns]
    for c in comunes:
        a, b = amp[c], ref[c]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            assert np.allclose(a.fillna(-9e9), b.fillna(-9e9)), f"difiere {c}"
        else:
            assert (a.astype(object).where(a.notna(), "NA") == b.astype(object).where(b.notna(), "NA")).all(), f"difiere {c}"
    # modo básico: centinelas sin reparar (conteos del cuaderno 1)
    n = bas.isna().sum()
    assert (n["vidas"], n["puntuacion"], n["comida_restante"], n["pildoras_restantes"]) == (1658, 1244, 1658, 3455)
    assert n["movimientos_validos"] == 1658 and n["pacman_x"] == 2886
    m = amp.isna().sum()
    assert m[["vidas", "puntuacion", "comida_restante", "pildoras_restantes"]].sum() == 0
    assert m["movimientos_validos"] == 2886
    assert amp["vidas"].between(1, 3).all() and amp["pierde_vida"].notna().all()
    # inferencia con una sola fila: no debe fallar ni modificar nada
    una = {k: v[v["partida_id"] == v["partida_id"].iloc[0]].head(8) for k, v in raw.items() if "partida_id" in v}
    assert len(limpiar(una, "ampliada")) > 0
    print("Columnas comparadas con el CSV de referencia:", len(comunes))
    print("Nulos básica vs ampliada (vidas, puntuacion, comida, pildoras, mov_validos):")
    print(pd.DataFrame({"basica": n, "ampliada": m}).loc[
        ["vidas", "puntuacion", "comida_restante", "pildoras_restantes", "movimientos_validos"]].to_string())
    print("cleaning.py OK")


if __name__ == "__main__":
    _autotest()