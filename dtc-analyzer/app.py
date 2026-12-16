# -*- coding: utf-8 -*-
"""
DTC-Analyzer — автономный анализ дитиокарбаматных производных гетероциклических аминов.

Запуск:   streamlit run app.py --theme.base light
Требуется: streamlit, rdkit, pandas, numpy, scikit-learn, matplotlib, seaborn, fpdf2
Внешние API и ИИ не используются: все расчёты выполняются средствами RDKit и scikit-learn на машине, где запущено приложение.
"""

# ============================ ИМПОРТЫ ============================
import io
import os
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

import matplotlib
matplotlib.use("Agg")  # безголовый бэкенд — рисуем в память
import matplotlib.pyplot as plt
import seaborn as sns

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, Draw, Lipinski, QED, rdFingerprintGenerator, rdMolDescriptors

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict

from fpdf import FPDF

RDLogger.DisableLog("rdApp.*")  # не засорять консоль сообщениями RDKit о плохих SMILES

# ============================ КОНСТАНТЫ ============================
# SMARTS дитиокарбамата из задания: N–C(=S)–S (эфир / тиол).
DTC_SMARTS = Chem.MolFromSmarts("[NX3][CX3](=[SX1])[SX2]")
# Дополнение: ионизированная форма (соли дитиокарбаминовых кислот, S–)
DTC_ANION_SMARTS = Chem.MolFromSmarts("[NX3][CX3](=[SX1])[SX1-]")

# Типы гетероциклов (порядок важен: сначала более специфичные)
HET_PATTERNS = [
    ("Бензотиазол", "c1ccc2scnc2c1"),
    ("Индол", "c1ccc2[n]ccc2c1"),
    ("Бензимидазол", "c1ccc2ncnc2c1"),
    ("Тиазол", "c1cscn1"),
    ("Пиримидин", "c1cncnc1"),
    ("Пиридин", "c1ccncc1"),
    ("Имидазол", "c1cnc[nX3]1"),
    ("Пиперазин", "N1CCNCC1"),
    ("Морфолин", "C1COCCN1"),
    ("Пиперидин", "C1CCNCC1"),
    ("Пирролидин", "C1CCNC1"),
]
HET_PATTERNS = [(n, Chem.MolFromSmarts(s)) for n, s in HET_PATTERNS]

# Дескрипторы, подаваемые в QSAR-модель
FEATURES = ["MolWt", "LogP", "TPSA", "HBD", "HBA", "RotB", "AromRings", "HeavyAtoms", "FracCSP3"]

# Названия колонок для интерфейса и CSV
RU = {
    "ID": "ID", "SMILES": "SMILES", "IC50": "IC50, мкМ",
    "MolWt": "Мол. масса", "LogP": "LogP", "TPSA": "TPSA",
    "HBD": "HBD", "HBA": "HBA", "RotB": "Вращ. связи", "AromRings": "Аром. кольца",
    "HeavyAtoms": "Тяжёлых атомов", "FracCSP3": "Доля sp3", "QED": "QED",
    "LipinskiViol": "Нарушений Липински",
    "has_DTC": "Дитиокарбамат", "has_Het": "Гетероцикл", "Het_type": "Тип гетероцикла",
    "Category": "Категория",
    "pIC50_pred": "Предск. pIC50", "IC50_pred": "Предск. IC50, мкМ", "pred_source": "Источник предсказания",
}

# Цветовая палитра (светлая тема)
C_BLUE, C_GREEN, C_RED, C_ORANGE, C_PURPLE, C_GRAY = "#2563eb", "#16a34a", "#dc2626", "#f59e0b", "#7c3aed", "#94a3b8"
CAT_COLORS = {
    "Оба фрагмента": C_GREEN,
    "Только ДТК": C_ORANGE,
    "Только гетероцикл": C_BLUE,
    "Ни один": C_GRAY,
}

# ============================ ДЕМО-ДАННЫЕ ============================
def demo_dataframe() -> pd.DataFrame:
    """8 тестовых соединений (значения IC50 — иллюстративные, не экспериментальные)."""
    data = [
        ("DTC-01", "Nc1cccnc1", 120.0),                                # 3-аминопиридин (без ДТК)
        ("DTC-02", "CSC(=S)Nc1cccnc1", 18.5),                          # ДТК пиридина
        ("DTC-03", "CSC(=S)Nc1ncccn1", 24.1),                          # ДТК пиримидина
        ("DTC-04", "S(Cc1ccccc1)C(=S)Nc1nccs1", 9.8),                  # ДТК 2-аминотиазола
        ("DTC-05", "Nc1nc2ccccc2s1", 64.0),                            # 2-аминобензотиазол (без ДТК)
        ("DTC-06", "CCSC(=S)Nc1nc2ccccc2s1", 5.2),                     # ДТК бензотиазола
        ("DTC-07", "CSC(=S)NCc1c[nH]c2ccccc12", 7.9),                  # ДТК на основе индола
        ("DTC-08", "CCN(CC)C(=S)SCc1ccccc1", 31.0),                    # ДТК без гетероцикла
    ]
    return pd.DataFrame(data, columns=["ID", "SMILES", "IC50"])


# ============================ ЗАГРУЗКА CSV ============================
def load_csv(file) -> pd.DataFrame:
    """Читает CSV (авто-разделитель, utf-8 / cp1251), приводит к колонкам ID, SMILES, IC50."""
    raw = file.getvalue()
    text = None
    for enc in ("utf-8-sig", "cp1251", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    low = {c.lower(): c for c in df.columns}

    smi_col = next((low[k] for k in ("smiles", "smile", "canonical_smiles") if k in low), None)
    if smi_col is None:
        raise ValueError("В файле нет колонки SMILES. Нужны колонки: ID, SMILES, IC50.")
    id_col = low.get("id")
    ic_col = next((low[k] for k in ("ic50", "ic_50", "ic50_um") if k in low), None)

    out = pd.DataFrame()
    out["ID"] = df[id_col].astype(str) if id_col else [f"C{i+1:03d}" for i in range(len(df))]
    out["SMILES"] = df[smi_col].astype(str).str.strip()
    if ic_col:
        s = df[ic_col].astype(str).str.replace(",", ".", regex=False).str.replace(r"[<>~=\s]", "", regex=True)
        out["IC50"] = pd.to_numeric(s, errors="coerce")
    else:
        out["IC50"] = np.nan
    out.loc[out["IC50"] <= 0, "IC50"] = np.nan  # неположительные IC50 бессмысленны

    # Уникальные ID
    seen = {}
    ids = []
    for x in out["ID"]:
        seen[x] = seen.get(x, 0) + 1
        ids.append(x if seen[x] == 1 else f"{x}_{seen[x]}")
    out["ID"] = ids
    return out


# ============================ ХИМИЧЕСКИЙ АНАЛИЗ ============================
def mol_to_png(mol, size=(320, 240)) -> bytes:
    """RDKit → PIL → PNG (байты)."""
    img = Draw.MolToImage(mol, size=size)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def detect_heterocycle(mol):
    """Возвращает (есть_гетероцикл, название_типа)."""
    for name, patt in HET_PATTERNS:
        if mol.HasSubstructMatch(patt):
            return True, name
    # общий случай: любое кольцо, содержащее не-углеродный атом
    for ring in mol.GetRingInfo().AtomRings():
        if any(mol.GetAtomWithIdx(i).GetSymbol() != "C" for i in ring):
            return True, "Другой гетероцикл"
    return False, "—"


def categorize(has_dtc: bool, has_het: bool) -> str:
    if has_dtc and has_het:
        return "Оба фрагмента"
    if has_dtc:
        return "Только ДТК"
    if has_het:
        return "Только гетероцикл"
    return "Ни один"


@st.cache_data(show_spinner=False)
def analyze(df_in: pd.DataFrame):
    """Валидация SMILES, дескрипторы, фрагменты, картинки, отпечатки. Результат кэшируется."""
    rows, invalid, imgs, fps, bvs = [], [], {}, [], []
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)

    for _, r in df_in.iterrows():
        cid, smi = str(r["ID"]), str(r["SMILES"]).strip()
        if not smi or smi.lower() == "nan":
            invalid.append({"ID": cid, "SMILES": smi, "Причина": "пустой SMILES"})
            continue
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                invalid.append({"ID": cid, "SMILES": smi, "Причина": "невалидный SMILES"})
                continue
            # Соли / смеси: оставляем самый крупный фрагмент для дескрипторов
            if len(Chem.GetMolFrags(mol)) > 1:
                mol = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumHeavyAtoms())

            has_dtc = mol.HasSubstructMatch(DTC_SMARTS) or mol.HasSubstructMatch(DTC_ANION_SMARTS)
            has_het, het_type = detect_heterocycle(mol)
            mw, logp = Descriptors.MolWt(mol), Crippen.MolLogP(mol)
            hbd, hba = Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol)
            viol = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)

            rows.append({
                "ID": cid, "SMILES": smi, "IC50": r["IC50"],
                "MolWt": mw, "LogP": logp, "TPSA": rdMolDescriptors.CalcTPSA(mol),
                "HBD": hbd, "HBA": hba,
                "RotB": rdMolDescriptors.CalcNumRotatableBonds(mol),
                "AromRings": rdMolDescriptors.CalcNumAromaticRings(mol),
                "HeavyAtoms": mol.GetNumHeavyAtoms(),
                "FracCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
                "QED": QED.qed(mol), "LipinskiViol": viol,
                "has_DTC": has_dtc, "has_Het": has_het, "Het_type": het_type,
                "Category": categorize(has_dtc, has_het),
            })
            imgs[cid] = mol_to_png(mol)
            fps.append(fpgen.GetFingerprintAsNumPy(mol).astype(float))
            bvs.append(fpgen.GetFingerprint(mol))
        except Exception as e:  # любая неожиданная ошибка не должна ронять приложение
            invalid.append({"ID": cid, "SMILES": smi, "Причина": f"ошибка обработки: {e}"})

    df = pd.DataFrame(rows)
    n = len(bvs)
    sim = np.zeros((n, n))
    for i in range(n):
        sim[i] = DataStructs.BulkTanimotoSimilarity(bvs[i], bvs)
    return {
        "df": df,
        "invalid": pd.DataFrame(invalid, columns=["ID", "SMILES", "Причина"]),
        "imgs": imgs,
        "sim": sim,
        "fp": np.vstack(fps) if fps else np.zeros((0, 512)),
    }


# ============================ QSAR-МОДЕЛЬ ============================
@st.cache_data(show_spinner=False)
def run_qsar(df: pd.DataFrame, fp: np.ndarray, target_mode: str, n_estimators: int, use_morgan: bool, seed: int):
    """
    RandomForest. Для размеченных соединений предсказание — внекроссвалидационное
    (Leave-One-Out при n ≤ 30, иначе 5-fold), чтобы метрики были честными.
    Для соединений без IC50 — предсказание модели, обученной на всех размеченных.
    Активность выражаем как pIC50 = 6 − log10(IC50, мкМ): чем больше, тем активнее.
    """
    lab = (df["IC50"].notna() & (df["IC50"] > 0)).to_numpy()
    if lab.sum() < 5:
        return None

    X = df[FEATURES].to_numpy(float)
    names = list(FEATURES)
    if use_morgan:
        X = np.hstack([X, fp])
        names += [f"bit_{i}" for i in range(fp.shape[1])]

    ic50 = df["IC50"].to_numpy(float)
    pic50 = np.where(lab, 6 - np.log10(np.where(lab, ic50, 1.0)), np.nan)
    y = pic50 if target_mode == "pIC50" else ic50

    rf = RandomForestRegressor(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
    n_lab = int(lab.sum())
    cv = LeaveOneOut() if n_lab <= 30 else KFold(5, shuffle=True, random_state=seed)
    cv_pred = cross_val_predict(rf, X[lab], y[lab], cv=cv)
    rf.fit(X[lab], y[lab])
    full = rf.predict(X)
    train_pred = full[lab]
    pred = full.copy()
    pred[lab] = cv_pred

    # приводим предсказание к pIC50 и IC50
    if target_mode == "pIC50":
        p_pic = pred
    else:
        p_pic = 6 - np.log10(np.clip(pred, 1e-9, None))
    p_ic = 10 ** (6 - p_pic)

    metrics = {
        "R2": r2_score(y[lab], cv_pred),
        "MAE": mean_absolute_error(y[lab], cv_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y[lab], cv_pred))),
        "R2_train": r2_score(y[lab], train_pred),
        "n_lab": n_lab,
        "cv": "Leave-One-Out" if n_lab <= 30 else "5-fold",
        "scale": "pIC50" if target_mode == "pIC50" else "IC50, мкМ",
    }
    imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
    source = np.where(lab, "кросс-валидация", "модель")
    return {
        "pIC50_pred": p_pic, "IC50_pred": p_ic, "source": source,
        "metrics": metrics, "importance": imp, "lab": lab,
        "pIC50_exp": pic50,
    }


# ============================ ГРАФИКИ ============================
sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "#fbfcfe", "axes.edgecolor": "#cbd5e1"})


def fig_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    return buf.getvalue()


def fig_hist(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    bins = int(min(12, max(3, len(df) // 2 + 1)))
    kde = len(df) > 2
    sns.histplot(df["MolWt"], bins=bins, kde=kde, color=C_BLUE, edgecolor="white", ax=axes[0])
    axes[0].set_title("Распределение молекулярной массы", fontweight="bold")
    axes[0].set_xlabel("Молекулярная масса, г/моль"); axes[0].set_ylabel("Число соединений")
    sns.histplot(df["LogP"], bins=bins, kde=kde, color=C_PURPLE, edgecolor="white", ax=axes[1])
    axes[1].set_title("Распределение LogP", fontweight="bold")
    axes[1].set_xlabel("LogP (Crippen)"); axes[1].set_ylabel("Число соединений")
    fig.tight_layout()
    return fig


def fig_logp_mw(df):
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for cat, color in CAT_COLORS.items():
        sub = df[df["Category"] == cat]
        if len(sub):
            ax.scatter(sub["MolWt"], sub["LogP"], s=130, color=color, edgecolor="white", linewidth=1.5, label=cat, zorder=3)
    for _, r in df.iterrows():
        ax.annotate(r["ID"], (r["MolWt"], r["LogP"]), xytext=(7, 6), textcoords="offset points", fontsize=9, color="#334155")
    ax.set_xlabel("Молекулярная масса, г/моль"); ax.set_ylabel("LogP")
    ax.set_title("LogP vs молекулярная масса", fontweight="bold")
    ax.legend(title="Фрагменты", frameon=True, loc="best")
    fig.tight_layout()
    return fig


def fig_pie(df):
    counts = df["Category"].value_counts().reindex(list(CAT_COLORS)).fillna(0).astype(int)
    counts = counts[counts > 0]
    fig, ax = plt.subplots(figsize=(6, 4.6))
    total = counts.sum()
    ax.pie(counts.values, labels=[f"{k} ({v})" for k, v in counts.items()],
           colors=[CAT_COLORS[k] for k in counts.index],
           autopct=lambda p: f"{p:.0f}%", startangle=90, pctdistance=0.78,
           wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
           textprops=dict(fontsize=10), counterclock=False)
    ax.text(0, 0, f"{total}\nсоед.", ha="center", va="center", fontsize=14, fontweight="bold", color="#1f2937")
    ax.set_title("Дитиокарбамат / гетероцикл", fontweight="bold")
    fig.tight_layout()
    return fig


def fig_qsar(df):
    """Две панели: pIC50 (эксп. vs предск.) и IC50 (лог-шкала)."""
    d = df[df["IC50"].notna()].copy()
    d["pexp"] = 6 - np.log10(d["IC50"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, (x, y, title, log) in zip(axes, [
        (d["pexp"], d["pIC50_pred"], "pIC50: эксперимент vs предсказание", False),
        (d["IC50"], d["IC50_pred"], "IC50, мкМ: эксперимент vs предсказание", True),
    ]):
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        pad = (hi - lo) * 0.08 if not log else 0
        lims = (lo * 0.8, hi * 1.25) if log else (lo - pad, hi + pad)
        ax.plot(lims, lims, "--", color=C_GRAY, label="y = x", zorder=1)
        for cat, color in CAT_COLORS.items():
            m = (d["Category"] == cat).to_numpy()
            if m.any():
                ax.scatter(x[m], y[m], s=120, color=color, edgecolor="white", linewidth=1.5, zorder=3, label=cat)
        for xi, yi, cid in zip(x, y, d["ID"]):
            ax.annotate(cid, (xi, yi), xytext=(6, 5), textcoords="offset points", fontsize=8.5, color="#334155")
        if log:
            ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel("Экспериментальное значение"); ax.set_ylabel("Предсказанное значение")
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def fig_importance(imp: pd.Series):
    top = imp.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(top.index, top.values, color=C_PURPLE, edgecolor="white")
    ax.set_title("Важность признаков (Random Forest)", fontweight="bold")
    ax.set_xlabel("Относительная важность")
    fig.tight_layout()
    return fig


def fig_sim(sim, ids):
    n = len(ids)
    fig, ax = plt.subplots(figsize=(max(5, 0.7 * n + 2), max(4, 0.6 * n + 1.5)))
    sns.heatmap(sim, xticklabels=ids, yticklabels=ids, cmap="YlGnBu", vmin=0, vmax=1,
                annot=n <= 12, fmt=".2f", annot_kws={"size": 8}, linewidths=0.5, linecolor="white",
                cbar_kws={"label": "Сходство Танимото"}, ax=ax)
    ax.set_title("Структурное сходство (Morgan, r=2)", fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    return fig


# ============================ ФАРМАЦЕВТИЧЕСКИЙ ПРОФИЛЬ (in silico) ============================
# Все функции этого блока — новые; существующий расчёт дескрипторов не изменён.
# Порог ESOL: logS ≥ -4 — высокая, -6 … -4 — средняя, < -6 — низкая растворимость (logS в моль/л).
SOL_HIGH, SOL_LOW = -4.0, -6.0

PHARMA_RU = {  # новые колонки для интерфейса и CSV
    "MolMR": "Молярная рефракция (MR)",
    "ESOL_logS": "logS (ESOL)",
    "Lip_status": "Правило Липински",
    "Solubility": "Ожидаемая растворимость",
    "DrugPotential": "Потенциал как лекарство",
}
LIP_GREEN, LIP_YELLOW, LIP_RED = "#dcfce7", "#fef9c3", "#fee2e2"  # заливка строк: 0 / 1 / 2+ нарушений


def lipinski_status(n_viol: int) -> str:
    """Текстовый статус по числу нарушений правила пяти Липински."""
    if n_viol == 0:
        return "Соответствует (0 нарушений)"
    if n_viol == 1:
        return "1 нарушение"
    return "2+ нарушений"


def esol_logs(mol, logp: float, mw: float) -> float:
    """Оценка водной растворимости logS по модели ESOL (Delaney, 2004):
    logS = 0.16 − 0.63·cLogP − 0.0062·MW + 0.066·RB − 0.74·AP,
    где RB — число вращаемых связей, AP — доля ароматических атомов среди тяжёлых."""
    heavy = mol.GetNumHeavyAtoms()
    ap = sum(a.GetIsAromatic() for a in mol.GetAtoms()) / heavy if heavy else 0.0
    rb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    return 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rb - 0.74 * ap


def solubility_class(logs: float) -> str:
    if logs >= SOL_HIGH:
        return "высокая"
    if logs >= SOL_LOW:
        return "средняя"
    return "низкая"


def drug_potential(n_viol: int, tpsa: float, rotb: int, sol: str) -> str:
    """Простая эвристика (не заменяет эксперимент):
    Высокий — 0 нарушений Липински, TPSA ≤ 140 и ≤ 10 вращаемых связей (критерии Вебера), растворимость не низкая;
    Низкий  — 2+ нарушений Липински ИЛИ не выполнены критерии Вебера;
    Средний — всё остальное."""
    veber_ok = (tpsa <= 140) and (rotb <= 10)
    if n_viol >= 2 or not veber_ok:
        return "Низкий"
    if n_viol == 0 and sol != "низкая":
        return "Высокий"
    return "Средний"


def add_pharma(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет к таблице дескрипторов новые фармацевтические колонки. Исходные колонки не меняются."""
    out = df.copy()
    mr, logs = [], []
    for smi, mw, logp in zip(out["SMILES"], out["MolWt"], out["LogP"]):
        try:
            mol = Chem.MolFromSmiles(str(smi).strip())
            if len(Chem.GetMolFrags(mol)) > 1:  # соли/смеси — как и в analyze(): самый крупный фрагмент
                mol = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumHeavyAtoms())
            mr.append(Crippen.MolMR(mol))
            logs.append(esol_logs(mol, logp, mw))
        except Exception:
            mr.append(np.nan)
            logs.append(np.nan)
    out["MolMR"], out["ESOL_logS"] = mr, logs
    out["Lip_status"] = [lipinski_status(int(v)) for v in out["LipinskiViol"]]
    out["Solubility"] = [solubility_class(v) if pd.notna(v) else "н/д" for v in out["ESOL_logS"]]
    out["DrugPotential"] = [drug_potential(int(v), t, r, sl) for v, t, r, sl in
                            zip(out["LipinskiViol"], out["TPSA"], out["RotB"], out["Solubility"])]
    return out


PHARMA_TABLE_COLS = ["ID", "SMILES", "IC50", "MolWt", "LogP", "TPSA", "HBD", "HBA", "RotB", "MolMR",
                     "ESOL_logS", "Lip_status", "Solubility", "DrugPotential"]


def pharma_table(df: pd.DataFrame) -> pd.DataFrame:
    """Таблица вкладки «Фармацевтический профиль» с русскими названиями колонок."""
    names = {**RU, **PHARMA_RU}
    names["Solubility"] = "Ожидаемая растворимость"
    return df[PHARMA_TABLE_COLS].rename(columns=names)


def style_pharma(tbl: pd.DataFrame):
    """Подсветка строк: зелёный — 0 нарушений, жёлтый — 1, красный — 2+."""
    key = PHARMA_RU["Lip_status"]

    def row_color(row):
        txt = row[key]
        color = LIP_GREEN if txt.startswith("Соответствует") else (LIP_YELLOW if txt.startswith("1 ") else LIP_RED)
        return [f"background-color: {color}; color: #1e293b"] * len(row)

    fmt = {RU["MolWt"]: "{:.1f}", RU["LogP"]: "{:.2f}", RU["TPSA"]: "{:.1f}", RU["IC50"]: "{:.2f}",
           PHARMA_RU["MolMR"]: "{:.1f}", PHARMA_RU["ESOL_logS"]: "{:.2f}"}
    return tbl.style.apply(row_color, axis=1).format(fmt, na_rep="—")


def _fmt(x, nd=2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def lipinski_paragraph(df: pd.DataFrame) -> str:
    """Абзац для отчёта: итог анализа in silico по правилу Липински и список наиболее перспективных соединений."""
    n_all = len(df)
    n_ok = int((df["LipinskiViol"] == 0).sum())
    text = (f"Анализ in silico по правилу Липински показал, что {n_ok} из {n_all} соединений соответствуют "
            f"критериям пероральной биодоступности (MW < 500, LogP < 5, HBD ≤ 5, HBA ≤ 10).")
    top = df[df["DrugPotential"] == "Высокий"].copy()
    if top.empty:
        return text + (" Соединений с высоким потенциалом как лекарства (0 нарушений Липински, критерии Вебера, "
                       "растворимость не ниже средней) в наборе не выявлено.")
    if top["IC50"].notna().any():
        top = top.sort_values("IC50", ascending=True, na_position="last")
    else:
        top = top.sort_values("QED", ascending=False)
    top = top.head(3)
    ids = ", ".join(top["ID"])
    vals = "; ".join(f"{r.ID}: MW = {_fmt(r.MolWt, 1)}, LogP = {_fmt(r.LogP)}, TPSA = {_fmt(r.TPSA, 1)}, "
                     f"logS (ESOL) = {_fmt(r.ESOL_logS)}" for r in top.itertuples())
    plural = len(top) > 1
    text += (f" Наиболее перспективными являются соединения {ids}" if plural
             else f" Наиболее перспективным является соединение {ids}")
    text += f", которые демонстрируют {vals}" if plural else f", которое демонстрирует {vals}"
    if top["IC50"].notna().any():
        ic = "; ".join(f"{r.ID} — {_fmt(r.IC50)} мкМ" for r in top.itertuples() if pd.notna(r.IC50))
        text += f" и наиболее высокую активность среди прошедших критерии (IC50: {ic})."
    else:
        text += " (данные IC50 для этих соединений не заданы)."
    text += (" Результаты получены расчётным путём (ESOL — оценка растворимости, правило Липински и критерии Вебера — "
             "эвристики) и требуют экспериментального подтверждения.")
    return text


# ============================ ЭКСПОРТ ============================
def export_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Таблица для показа/CSV: русские названия колонок."""
    cols = [c for c in RU if c in df.columns]
    out = df[cols].copy()
    out["has_DTC"] = out["has_DTC"].map({True: "Да", False: "Нет"})
    out["has_Het"] = out["has_Het"].map({True: "Да", False: "Нет"})
    return out.rename(columns=RU)


def export_full_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """CSV-экспорт: прежние колонки (export_dataframe) + новые фармацевтические колонки."""
    base = export_dataframe(df)
    extra = df[[c for c in PHARMA_RU if c in df.columns]].rename(columns=PHARMA_RU)
    return pd.concat([base, extra], axis=1)


def style_table(df_ru: pd.DataFrame):
    """Подсветка: тяжёлые молекулы — красным, лёгкие — зелёным, и т.д."""
    sty = df_ru.style
    fmt = {RU["MolWt"]: "{:.1f}", RU["LogP"]: "{:.2f}", RU["TPSA"]: "{:.1f}",
           RU["FracCSP3"]: "{:.2f}", RU["QED"]: "{:.2f}", RU["IC50"]: "{:.2f}",
           RU["pIC50_pred"]: "{:.2f}", RU["IC50_pred"]: "{:.2f}"}
    sty = sty.format({k: v for k, v in fmt.items() if k in df_ru.columns}, na_rep="—")
    for col, cmap in [("MolWt", "RdYlGn_r"), ("LogP", "RdYlGn_r"), ("TPSA", "RdYlGn_r"), ("QED", "RdYlGn"),
                      ("LipinskiViol", "RdYlGn_r"), ("pIC50_pred", "RdYlGn")]:
        if RU[col] in df_ru.columns and df_ru[RU[col]].notna().any():
            sty = sty.background_gradient(cmap=cmap, subset=[RU[col]])
    return sty


def show_df(obj):
    """Совместимость с разными версиями Streamlit (width='stretch' / use_container_width)."""
    try:
        st.dataframe(obj, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(obj, use_container_width=True, hide_index=True)


class ReportPDF(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"DTC-Analyzer · стр. {self.page_no()}", align="C")


def _pdf_table(pdf, header, rows, widths):
    pdf.set_font("DejaVu", "B", 9)
    pdf.set_fill_color(37, 99, 235)
    pdf.set_text_color(255, 255, 255)
    for h, w in zip(header, widths):
        pdf.cell(w, 7, h, border=1, align="C", fill=True)
    pdf.ln(7)
    pdf.set_font("DejaVu", "", 9)
    pdf.set_text_color(30, 41, 59)
    for i, row in enumerate(rows):
        pdf.set_fill_color(241, 245, 249) if i % 2 == 0 else pdf.set_fill_color(255, 255, 255)
        for v, w in zip(row, widths):
            pdf.cell(w, 6.5, str(v), border=1, align="C", fill=True)
        pdf.ln(6.5)
    pdf.ln(3)


def build_pdf(df, invalid_n, metrics, figs, imgs, rank_col, rank_label, pharma_text=None) -> bytes:
    font_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")  # DejaVu лежит внутри matplotlib
    pdf = ReportPDF(format="A4")
    pdf.add_font("DejaVu", "", os.path.join(font_dir, "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", os.path.join(font_dir, "DejaVuSans-Bold.ttf"))
    pdf.set_auto_page_break(True, 16)
    pdf.add_page()

    def h2(text):
        pdf.ln(2)
        pdf.set_font("DejaVu", "B", 13)
        pdf.set_text_color(37, 99, 235)
        pdf.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(30, 41, 59)

    def para(text, size=10):
        pdf.set_font("DejaVu", "", size)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")

    # --- Заголовок
    pdf.set_font("DejaVu", "B", 17)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 9, "Отчёт: анализ дитиокарбаматных производных гетероциклических аминов",
                   new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 9)
    pdf.set_text_color(110, 110, 110)
    pdf.cell(0, 6, f"Сформирован: {datetime.now():%d.%m.%Y %H:%M}", new_x="LMARGIN", new_y="NEXT")

    # --- Сводка
    h2("1. Сводка")
    n_dtc, n_het = int(df["has_DTC"].sum()), int(df["has_Het"].sum())
    n_both = int((df["has_DTC"] & df["has_Het"]).sum())
    n_ic = int(df["IC50"].notna().sum())
    para(f"Всего обработано соединений: {len(df) + invalid_n} (валидных: {len(df)}, пропущено: {invalid_n}).\n"
         f"Содержат дитиокарбамат: {n_dtc}; гетероцикл: {n_het}; оба фрагмента: {n_both}.\n"
         f"Соединений с известным IC50: {n_ic}.\n"
         f"Средний QED: {df['QED'].mean():.2f}; нарушений правила Липински в сумме: {int(df['LipinskiViol'].sum())}.")

    # --- Дескрипторы
    h2("2. Дескрипторы (среднее / мин / макс)")
    rows = []
    for c, label in [("MolWt", "Мол. масса"), ("LogP", "LogP"), ("TPSA", "TPSA"), ("HBD", "HBD"),
                     ("HBA", "HBA"), ("RotB", "Вращ. связи"), ("AromRings", "Аром. кольца")]:
        rows.append([label, f"{df[c].mean():.2f}", f"{df[c].min():.2f}", f"{df[c].max():.2f}"])
    _pdf_table(pdf, ["Дескриптор", "Среднее", "Мин", "Макс"], rows, [60, 40, 40, 40])

    # --- Лучшие / худшие
    h2("3. Лучшие и худшие соединения")
    para(f"Ранжирование: {rank_label}.", 9)
    srt = df.dropna(subset=[rank_col]).sort_values(rank_col, ascending=False)
    k = min(3, len(srt))
    if k:
        def mk(sub):
            return [[r["ID"][:16], f"{r[rank_col]:.2f}", r["Category"], r["Het_type"]] for _, r in sub.iterrows()]
        pdf.set_font("DejaVu", "B", 10); pdf.cell(0, 7, "Лучшие:", new_x="LMARGIN", new_y="NEXT")
        _pdf_table(pdf, ["ID", rank_col if rank_col == "QED" else "Предск. pIC50", "Категория", "Гетероцикл"],
                   mk(srt.head(k)), [32, 38, 62, 48])
        pdf.set_font("DejaVu", "B", 10); pdf.cell(0, 7, "Худшие:", new_x="LMARGIN", new_y="NEXT")
        _pdf_table(pdf, ["ID", rank_col if rank_col == "QED" else "Предск. pIC50", "Категория", "Гетероцикл"],
                   mk(srt.tail(k).iloc[::-1]), [32, 38, 62, 48])

    # --- Модель
    h2("4. QSAR-модель")
    if metrics:
        para(f"Random Forest, валидация: {metrics['cv']}, размеченных соединений: {metrics['n_lab']}.\n"
             f"Шкала метрик: {metrics['scale']}.\n"
             f"R² (CV) = {metrics['R2']:.3f};  MAE = {metrics['MAE']:.3f};  RMSE = {metrics['RMSE']:.3f};  "
             f"R² (обучение) = {metrics['R2_train']:.3f}.")
    else:
        para("Модель не построена: нужно минимум 5 соединений с известным IC50.")

    # --- Фармацевтический профиль (добавлено)
    if pharma_text and "DrugPotential" in df.columns:
        h2("4а. Фармацевтический профиль (in silico)")
        para(pharma_text)
        pdf.ln(2)
        short = {0: "0", 1: "1"}
        rows_ph = [[r["ID"][:14], f"{r['MolWt']:.1f}", f"{r['LogP']:.2f}", f"{r['TPSA']:.1f}",
                    f"{r['MolMR']:.1f}", short.get(int(r["LipinskiViol"]), "2+"),
                    r["Solubility"], r["DrugPotential"]] for _, r in df.head(30).iterrows()]
        _pdf_table(pdf, ["ID", "MW", "LogP", "TPSA", "MR", "Нарушений", "Раств.", "Потенциал"],
                   rows_ph, [34, 20, 20, 20, 20, 24, 26, 26])
        if len(df) > 30:
            para(f"Показаны первые 30 из {len(df)} соединений; полная таблица — в CSV.", 8)

    # --- Графики
    pdf.add_page()  # графики — с новой страницы
    h2("5. Графики")
    for name in ("hist", "logp_mw", "pie", "qsar"):
        if name in figs:
            pdf.image(io.BytesIO(figs[name]), w=170 if name != "pie" else 110, x=pdf.l_margin + (0 if name != "pie" else 30))
            pdf.ln(3)

    # --- Структуры
    h2("6. Структуры")
    ids = list(df["ID"])[:12]
    x0, cell_w, cell_h = pdf.l_margin, 46, 42
    for i, cid in enumerate(ids):
        if i % 4 == 0:
            if pdf.get_y() + cell_h + 8 > pdf.h - 20:
                pdf.add_page()
            y_row = pdf.get_y()
        x = x0 + (i % 4) * cell_w
        pdf.image(io.BytesIO(imgs[cid]), x=x, y=y_row, w=cell_w - 2)
        pdf.set_xy(x, y_row + cell_h - 4)
        pdf.set_font("DejaVu", "", 8)
        pdf.cell(cell_w - 2, 5, cid[:18], align="C")
        if i % 4 == 3 or i == len(ids) - 1:
            pdf.set_y(y_row + cell_h + 4)

    return bytes(pdf.output())


# ============================ ИНТЕРФЕЙС ============================
st.set_page_config(page_title="DTC-Analyzer", page_icon="🧪", layout="wide")

st.markdown("""
<style>
.stApp {background:#f6f8fc;}
[data-testid="stSidebar"] {background:#eaf0fb;}
.stMarkdown, .stMarkdown p, .stMarkdown li, [data-testid="stWidgetLabel"] p,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] p {color:#1f2937;}
.hero {background:linear-gradient(90deg,#2563eb 0%,#7c3aed 100%); padding:26px 32px; border-radius:16px;
       margin-bottom:18px; box-shadow:0 6px 18px rgba(37,99,235,.25);}
.hero h1, .hero p {color:#ffffff !important; margin:0;}
.hero h1 {font-size:2.2rem; font-weight:800;}
.hero p {opacity:.92; margin-top:6px; font-size:1.05rem;}
[data-testid="stMetric"] {background:#ffffff; border-radius:12px; padding:14px 16px;
       border-left:6px solid #2563eb; box-shadow:0 2px 8px rgba(15,23,42,.07);}
h2, h3 {color:#1e3a8a !important; font-weight:700;}
.stTabs [data-baseweb="tab"] {font-size:1.05rem; font-weight:600;}
.badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem; font-weight:600; margin-right:4px;}
</style>
<div class="hero">
  <h1>🧪 DTC-Analyzer</h1>
  <p>Анализ дитиокарбаматных производных гетероциклических аминов: дескрипторы, фрагменты, QSAR, отчёты — без внешних API и ИИ</p>
</div>
""", unsafe_allow_html=True)

# ---------- Боковая панель ----------
with st.sidebar:
    st.header("⚙️ Данные и настройки")
    uploaded = st.file_uploader("Загрузите CSV (ID, SMILES, IC50)", type=["csv", "txt"])
    c1, c2 = st.columns(2)
    if c1.button("🧪 Демо-данные"):
        st.session_state["demo"] = True
    if c2.button("🗑️ Сброс"):
        st.session_state["demo"] = False
    st.download_button("📄 Шаблон CSV (демо)", demo_dataframe().to_csv(index=False).encode("utf-8-sig"),
                       file_name="demo_dtc.csv", mime="text/csv")

    st.subheader("Модель QSAR")
    target_mode = st.selectbox("Целевая переменная", ["pIC50", "IC50 (мкМ)"],
                               help="pIC50 = 6 − log10(IC50, мкМ). Для IC50 в мкМ рекомендуется pIC50.")
    n_estimators = st.slider("Деревьев в Random Forest", 50, 500, 200, 50)
    use_morgan = st.checkbox("Добавить отпечатки Morgan в признаки", value=False,
                             help="Полезно при >30 соединений; на малых выборках лучше выключить.")
    seed = st.number_input("Random seed", 0, 9999, 42)
    st.caption("IC50 предполагается в мкМ. Строки с пустым IC50 модель не обучает, но предсказывает.")

# ---------- Выбор источника данных ----------
df_in, source_label = None, ""
if uploaded is not None:
    try:
        df_in, source_label = load_csv(uploaded), f"файл «{uploaded.name}»"
    except Exception as e:
        st.error(f"Не удалось прочитать файл: {e}")
        st.stop()
elif st.session_state.get("demo"):
    df_in, source_label = demo_dataframe(), "демо-набор (значения IC50 иллюстративные)"

if df_in is None:
    st.info("👈 Загрузите CSV-файл с колонками **ID, SMILES, IC50** (IC50 можно оставить пустым) "
            "или нажмите **«Демо-данные»** в боковой панели.")
    st.markdown("""
**Что умеет программа**
- проверяет SMILES и считает дескрипторы (мол. масса, LogP, TPSA, HBD, HBA, вращаемые связи, ароматические кольца, QED, правило Липински);
- находит фрагмент дитиокарбамата и тип гетероцикла, рисует структуры;
- строит графики и QSAR-модель (Random Forest) по IC50;
- считает фармацевтический профиль (Липински, MR, ESOL, потенциал как лекарство);
- экспортирует таблицу в CSV и отчёт в PDF.
""")
    st.stop()

# ---------- Анализ ----------
with st.spinner("Считаю дескрипторы…"):
    res = analyze(df_in)
df, invalid, imgs = res["df"].copy(), res["invalid"], res["imgs"]

if df.empty:
    st.error("Не найдено ни одного валидного SMILES. Проверьте файл.")
    if not invalid.empty:
        show_df(invalid)
    st.stop()

# ---------- QSAR ----------
qsar = run_qsar(df, res["fp"], "pIC50" if target_mode == "pIC50" else "IC50", n_estimators, use_morgan, int(seed))
if qsar:
    df["pIC50_pred"], df["IC50_pred"], df["pred_source"] = qsar["pIC50_pred"], qsar["IC50_pred"], qsar["source"]
    rank_col, rank_label = "pIC50_pred", "по предсказанной активности (pIC50, выше — лучше)"
else:
    rank_col, rank_label = "QED", "по QED (модель не построена — нет данных IC50)"

df = add_pharma(df)  # новые фармацевтические колонки (исходные не меняются)

figs = {}  # PNG-графики для PDF

tab_data, tab_desc, tab_model, tab_pharma, tab_report = st.tabs(
    ["📋 Данные", "📊 Дескрипторы", "🤖 Модель QSAR", "💊 Фармацевтический профиль", "📑 Отчёт"])

# ======== Вкладка «Данные» ========
with tab_data:
    st.subheader(f"Источник: {source_label}")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Всего строк", len(df_in))
    m2.metric("Валидных", len(df))
    m3.metric("Пропущено", len(invalid))
    m4.metric("С ДТК-фрагментом", int(df["has_DTC"].sum()))
    m5.metric("С гетероциклом", int(df["has_Het"].sum()))

    if not invalid.empty:
        st.warning(f"⚠️ Пропущено соединений с некорректным SMILES: {len(invalid)}. Остальные обработаны.")
        with st.expander("Показать пропущенные строки"):
            show_df(invalid)

    st.subheader("Структуры")
    cols = st.columns(4)
    for i, (_, r) in enumerate(df.iterrows()):
        with cols[i % 4]:
            st.image(imgs[r["ID"]], width=260)
            ic = "—" if pd.isna(r["IC50"]) else f"{r['IC50']:.2f} мкМ"
            st.markdown(f"**{r['ID']}** · IC50: {ic}  \n"
                        f"<span class='badge' style='background:{CAT_COLORS[r['Category']]}22;color:{CAT_COLORS[r['Category']]}'>"
                        f"{r['Category']}</span> {r['Het_type'] if r['Het_type'] != '—' else ''}",
                        unsafe_allow_html=True)

    st.subheader("Исходная таблица")
    show_df(df_in)

# ======== Вкладка «Дескрипторы» ========
with tab_desc:
    st.subheader("Таблица дескрипторов")
    st.caption("Подсветка: для мол. массы, LogP, TPSA, числа нарушений Липински — зелёный = низкие, красный = высокие; "
               "для QED и предсказанной pIC50 — наоборот.")
    show_df(style_table(export_dataframe(df)))

    st.subheader("Распределения")
    f = fig_hist(df); figs["hist"] = fig_png(f); st.pyplot(f); plt.close(f)

    cA, cB = st.columns([3, 2])
    with cA:
        st.subheader("LogP vs молекулярная масса")
        f = fig_logp_mw(df); figs["logp_mw"] = fig_png(f); st.pyplot(f); plt.close(f)
    with cB:
        st.subheader("Фрагменты")
        f = fig_pie(df); figs["pie"] = fig_png(f); st.pyplot(f); plt.close(f)

    st.subheader("Структурное сходство соединений")
    if len(df) >= 2:
        f = fig_sim(res["sim"], list(df["ID"])); st.pyplot(f); plt.close(f)
    else:
        st.info("Для матрицы сходства нужно минимум 2 соединения.")

# ======== Вкладка «Модель QSAR» ========
with tab_model:
    if not qsar:
        n_lab = int(df["IC50"].notna().sum())
        st.info(f"Для построения модели нужно минимум 5 соединений с известным IC50 (сейчас: {n_lab}). "
                "Загрузите файл с заполненной колонкой IC50.")
        met = None
    else:
        met = qsar["metrics"]
        st.subheader("Метрики модели Random Forest")
        st.caption(f"Валидация: {met['cv']} · размеченных соединений: {met['n_lab']} · шкала: {met['scale']}. "
                   "Метрики считаются по предсказаниям вне обучающей выборки.")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("R² (CV)", f"{met['R2']:.3f}")
        k2.metric("MAE", f"{met['MAE']:.3f}")
        k3.metric("RMSE", f"{met['RMSE']:.3f}")
        k4.metric("R² (обучение)", f"{met['R2_train']:.3f}")
        if met["n_lab"] < 15:
            st.warning("Выборка очень мала (<15 соединений): метрики нестабильны, модель носит демонстрационный характер.")

        f = fig_qsar(df); figs["qsar"] = fig_png(f); st.pyplot(f); plt.close(f)

        cI, cT = st.columns([2, 3])
        with cI:
            f = fig_importance(qsar["importance"]); st.pyplot(f); plt.close(f)
        with cT:
            st.subheader("Рейтинг по предсказанной активности")
            rk = df.sort_values("pIC50_pred", ascending=False)[
                ["ID", "Category", "IC50", "pIC50_pred", "IC50_pred", "pred_source"]].rename(columns=RU)
            show_df(rk.style.format({RU["IC50"]: "{:.2f}", RU["pIC50_pred"]: "{:.2f}", RU["IC50_pred"]: "{:.2f}"}, na_rep="—")
                    .background_gradient(cmap="RdYlGn", subset=[RU["pIC50_pred"]]))
            if (qsar["lab"] == False).any():
                st.caption("Для соединений без IC50 показано предсказание финальной модели.")

# ======== Вкладка «Фармацевтический профиль» ========
with tab_pharma:
    st.subheader("Фармацевтический профиль (Pharma Profile)")
    st.caption("Расчёт in silico. Правило пяти Липински: MW < 500, LogP < 5, HBD ≤ 5, HBA ≤ 10. "
               "Растворимость — модель ESOL (Delaney): logS ≥ −4 — высокая, от −6 до −4 — средняя, < −6 — низкая. "
               "«Потенциал как лекарство»: Высокий — 0 нарушений Липински, TPSA ≤ 140, ≤ 10 вращаемых связей, "
               "растворимость не низкая; Низкий — 2+ нарушений или не выполнены критерии Вебера; иначе Средний.")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Соответствуют (0 нарушений)", int((df["LipinskiViol"] == 0).sum()))
    p2.metric("1 нарушение", int((df["LipinskiViol"] == 1).sum()))
    p3.metric("2+ нарушений", int((df["LipinskiViol"] >= 2).sum()))
    p4.metric("Высокий потенциал", int((df["DrugPotential"] == "Высокий").sum()))
    st.markdown("<span class='badge' style='background:#dcfce7;color:#166534'>зелёный — 0 нарушений</span>"
                "<span class='badge' style='background:#fef9c3;color:#854d0e'>жёлтый — 1 нарушение</span>"
                "<span class='badge' style='background:#fee2e2;color:#991b1b'>красный — 2+ нарушений</span>",
                unsafe_allow_html=True)
    show_df(style_pharma(pharma_table(df)))
    st.markdown("**Заключение для отчёта**")
    st.info(lipinski_paragraph(df))

# ======== Вкладка «Отчёт» ========
with tab_report:
    st.subheader("Сводка")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Валидных соединений", len(df))
    r2.metric("Средняя мол. масса", f"{df['MolWt'].mean():.1f}")
    r3.metric("Средний LogP", f"{df['LogP'].mean():.2f}")
    r4.metric("Средний QED", f"{df['QED'].mean():.2f}")

    st.markdown("**Фармацевтический анализ in silico**")
    st.write(lipinski_paragraph(df))

    st.markdown("**Средние значения дескрипторов**")
    means = df[["MolWt", "LogP", "TPSA", "HBD", "HBA", "RotB", "AromRings"]].agg(["mean", "min", "max"]).T
    means.columns = ["Среднее", "Мин", "Макс"]
    means.index = [RU[i] for i in means.index]
    st.dataframe(means.round(2))

    srt = df.sort_values(rank_col, ascending=False)
    st.markdown(f"**Лучшие и худшие** ({rank_label})")
    bw1, bw2 = st.columns(2)
    k = min(3, len(srt))
    cols_show = ["ID", "Category", rank_col]
    with bw1:
        st.success("🏆 Лучшие")
        st.dataframe(srt.head(k)[cols_show].rename(columns={**RU, "QED": "QED"}).round(2), hide_index=True)
    with bw2:
        st.error("⚠️ Худшие")
        st.dataframe(srt.tail(k).iloc[::-1][cols_show].rename(columns={**RU, "QED": "QED"}).round(2), hide_index=True)

    st.subheader("Экспорт")
    e1, e2 = st.columns(2)
    csv_bytes = export_full_dataframe(df).to_csv(index=False).encode("utf-8-sig")  # utf-8-sig — корректно открывается в Excel
    e1.download_button("⬇️ Скачать результаты CSV", csv_bytes, file_name="dtc_results.csv", mime="text/csv")
    try:
        pdf_bytes = build_pdf(df, len(invalid), met, figs, imgs, rank_col, rank_label, pharma_text=lipinski_paragraph(df))
        e2.download_button("⬇️ Скачать отчёт PDF", pdf_bytes, file_name="dtc_report.pdf", mime="application/pdf")
    except Exception as e:
        e2.error(f"Не удалось сформировать PDF: {e}")

st.caption("DTC-Analyzer · расчёты выполняются средствами RDKit и scikit-learn на сервере/компьютере, где запущено приложение; внешние сервисы не используются. "
           "Демо-значения IC50 — иллюстративные.")


# ============================ ИНСТРУКЦИЯ ============================
# УСТАНОВКА (Python 3.9+):
#     pip install streamlit rdkit pandas numpy scikit-learn matplotlib seaborn fpdf2
#   (пакет для PDF называется fpdf2, импортируется как fpdf; старый «fpdf» не поддерживает кириллицу)
#
# ЗАПУСК:
#     streamlit run app.py --theme.base light
#   Откроется страница http://localhost:8501
#
# ФОРМАТ CSV:
#     ID,SMILES,IC50
#     C1,CSC(=S)Nc1cccnc1,18.5
#     C2,Nc1ncccn1,
#   IC50 — в мкМ, можно оставлять пустым. Разделитель (запятая или «;») определяется автоматически.
