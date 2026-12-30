"""
DataPilot — Qwen3 8B + LangGraph + DuckDB + Plotly İnteraktif Veri Analiz Ajanı
Çalıştırmak için (Anaconda Prompt):
    conda activate datapilot
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import re
from typing import Any, TypedDict

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 1. SAYFA AYARLARI VE KOYU TEMA CSS (Görsel Taslağa Birebir Uyumlu)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DataPilot — AI Data Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: radial-gradient(circle at 18% 12%, #1C1642 0%, #0B0D1C 52%, #070812 100%);
    color: #E2E8F0;
}
section[data-testid="stSidebar"] {
    background: #0D1022;
    border-right: 1px solid rgba(139, 92, 246, 0.25);
}
.dp-window-bar {
    display: flex;
    align-items: center;
    gap: 7px;
    padding: 10px 14px 6px 14px;
}
.dp-dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
.dp-dot-red { background: #FF5F56; }
.dp-dot-yellow { background: #FFBD2E; }
.dp-dot-green { background: #27C93F; }

.dp-panel {
    background: rgba(17, 20, 40, 0.82);
    border: 1px solid rgba(139, 92, 246, 0.42);
    border-radius: 18px;
    padding: 16px 18px;
    margin-bottom: 16px;
    box-shadow: 0 10px 36px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.05);
}
.dp-assistant-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 14px 12px 14px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    margin-bottom: 12px;
}
.dp-assistant-title {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 19px;
    font-weight: 700;
    color: #F8FAFC;
}
.dp-icon-badge {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: linear-gradient(135deg, #8B5CF6, #3B82F6);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
}
.dp-pill {
    font-size: 11px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.14);
    color: #38BDF8;
    border: 1px solid rgba(56, 189, 248, 0.35);
}
.dp-user-bubble {
    background: linear-gradient(135deg, #9333EA 0%, #3B82F6 100%);
    color: #FFFFFF;
    padding: 12px 16px;
    border-radius: 14px 14px 4px 14px;
    margin: 8px 0 12px auto;
    max-width: 90%;
    font-size: 14px;
    font-weight: 500;
    box-shadow: 0 6px 20px rgba(139, 92, 246, 0.35);
}
.dp-ai-box {
    background: rgba(24, 28, 54, 0.92);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 14px;
}
.dp-card-title {
    font-size: 15px;
    font-weight: 600;
    color: #F1F5F9;
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.dp-chart-tag {
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 8px;
    background: rgba(139, 92, 246, 0.2);
    color: #C4B5FD;
    border: 1px solid rgba(139, 92, 246, 0.38);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 2. VERİ YÜKLEME, TÜRKÇE SÜTUN TEMİZLEME VE SALT OKUNUR DUCKDB SANDBOX
# ---------------------------------------------------------------------------
TR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|"
    r"ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|LOAD|INSTALL|SET)\b",
    re.IGNORECASE,
)


def clean_col(name: str) -> str:
    s = str(name).translate(TR_MAP).lower().strip()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "col"


def load_uploaded_file(filename: str, raw_bytes: bytes) -> tuple[duckdb.DuckDBPyConnection, pd.DataFrame, str]:
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext in ("xlsx", "xls"):
        df = pd.read_excel(io.BytesIO(raw_bytes))
    elif ext == "csv":
        df = None
        for enc in ("utf-8-sig", "utf-8", "cp1254", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, sep=None, engine="python")
                break
            except Exception:
                continue
        if df is None:
            df = pd.read_csv(io.BytesIO(raw_bytes))
    else:
        raise ValueError("Lütfen yalnızca CSV veya Excel (.xlsx, .xls) dosyası yükleyin.")

    # Benzersiz ve SQL dostu sütun adları oluştur
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for c in df.columns:
        base = clean_col(c)
        if base in seen:
            seen[base] += 1
            new_cols.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 0
            new_cols.append(base)
    df.columns = new_cols

    con = duckdb.connect(":memory:")
    con.register("tmp_df", df)
    con.execute("CREATE TABLE veri AS SELECT * FROM tmp_df")
    con.unregister("tmp_df")
    con.execute("SET enable_external_access = false;")

    schema_text = build_schema_summary(con, "veri")
    return con, df, schema_text


def build_schema_summary(con: duckdb.DuckDBPyConnection, table_name: str = "veri") -> str:
    cols = con.execute(f"DESCRIBE {table_name}").fetchall()
    row_cnt = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    lines = [f"Tablo: {table_name} (Toplam Satır: {row_cnt})"]
    for col_name, col_type, *_ in cols:
        mn, mx, nulls = con.execute(
            f'SELECT MIN("{col_name}"), MAX("{col_name}"), COUNT(*) - COUNT("{col_name}") FROM {table_name}'
        ).fetchone()
        mn_s = str(mn)[:30] if mn is not None else "None"
        mx_s = str(mx)[:30] if mx is not None else "None"
        lines.append(f"- {col_name} ({col_type}) | min={mn_s}, max={mx_s}, null={nulls}")
    sample_df = con.execute(f"SELECT * FROM {table_name} LIMIT 2").fetchdf()
    sample = [{k: str(v)[:30] for k, v in row.items()} for row in sample_df.to_dict(orient="records")]
    lines.append(f"Örnek Satırlar: {sample}")
    return "\n".join(lines)


def run_safe_sql(con: duckdb.DuckDBPyConnection, sql: str) -> tuple[pd.DataFrame | None, str | None]:
    clean = re.sub(r"```(?:sql)?|```", "", sql, flags=re.IGNORECASE).strip().rstrip(";").strip()
    if not clean:
        return None, "Boş SQL sorgusu."
    if ";" in clean or not re.match(r"^(SELECT|WITH)\b", clean, re.IGNORECASE):
        return None, "Salt okunur ortamda yalnızca tekil SELECT veya WITH sorgusuna izin verilir."
    if FORBIDDEN_SQL.search(clean):
        return None, "Salt okunur ortamda yasaklı SQL komutu tespit edildi."
    try:
        df = con.execute(clean).fetchdf()
        return df, None
    except Exception as exc:
        return None, str(exc)


# ---------------------------------------------------------------------------
# 3. OLLAMA (QWEN3 8B) İSTEMCİSİ VE GÜVENLİ JSON AYRIŞTIRICI
# ---------------------------------------------------------------------------
class SubTask(BaseModel):
    title: str
    objective: str
    chart_type: str | None = "bar"


class AnalysisPlan(BaseModel):
    subtasks: list[SubTask] = Field(min_length=1)


class SQLQuery(BaseModel):
    sql: str


class ChartConfig(BaseModel):
    chart_type: str | None = "bar"
    title: str | None = "Analiz Grafiği"
    x_col: str | None = ""
    y_col: str | None = ""


JSON_EXAMPLES = {
    AnalysisPlan: (
        '{"subtasks": ['
        '{"title": "En Yüksek Değerli İlk 10 Kayıt", "objective": "Sayısal metriğe göre ilk 10 kaydı sırala", "chart_type": "bar"}, '
        '{"title": "Kategori Dağılımı", "objective": "Kategorilere göre toplam veya yüzde dağılımını hesapla", "chart_type": "pie"}'
        "]}"
    ),
    SQLQuery: '{"sql": "SELECT kategori, COUNT(*) AS adet FROM veri GROUP BY kategori ORDER BY adet DESC LIMIT 10"}',
    ChartConfig: '{"chart_type": "bar", "title": "Kategori Dağılımı", "x_col": "kategori", "y_col": "adet"}',
}


def call_qwen(
    prompt: str,
    model_name: str,
    base_url: str,
    temperature: float = 0.0,
    as_json: bool = False,
) -> str:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "Kısa, net ve doğrudan istenen formatta yanıt ver."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": temperature,
            "num_ctx": 16384,
            "num_predict": 4096,
        },
    }
    if as_json:
        payload["format"] = "json"

    url = base_url.rstrip("/") + "/api/chat"
    resp = requests.post(url, json=payload, timeout=180)
    resp.raise_for_status()
    msg = resp.json().get("message", {})
    text = (msg.get("content") or "").strip()
    if not text:
        text = (msg.get("thinking") or "").strip()
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def ask_structured(schema_cls: type[BaseModel], prompt: str, model_name: str, base_url: str):
    full_prompt = (
        f"{prompt}\n\n"
        f"Sadece aşağıdaki örnek formatta tek bir geçerli JSON döndür:\n"
        f"{JSON_EXAMPLES[schema_cls]}"
    )
    raw = call_qwen(full_prompt, model_name=model_name, base_url=base_url, temperature=0.0, as_json=True)
    raw = re.sub(r"```(?:json)?|```", "", raw, flags=re.IGNORECASE).strip()

    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    idx = 0
    while idx < len(raw):
        start = raw.find("{", idx)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(raw, start)
            if isinstance(obj, dict):
                candidates.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = start + 1

    last_err = None
    for obj in reversed(candidates):
        try:
            return schema_cls.model_validate(obj)
        except Exception as exc:
            last_err = exc

    raise ValueError(f"JSON doğrulama hatası: {last_err}\nHam çıktı:\n{raw[:500]}")


# ---------------------------------------------------------------------------
# 4. AKILLI PLOTLY GRAFİK ÜRETİCİ (Çubuk, Pasta, Dağılım, Histogram, Alan)
# ---------------------------------------------------------------------------
NEON_PALETTE = ["#8B5CF6", "#38BDF8", "#A855F7", "#22D3EE", "#EC4899", "#60A5FA", "#818CF8"]
CHART_LABELS_TR = {
    "bar": "Çubuk Grafik",
    "pie": "Pasta Grafik",
    "scatter": "Dağılım Grafiği",
    "histogram": "Histogram",
    "area": "Trend / Alan Grafiği",
    "line": "Çizgi Grafik",
}


def normalize_chart_type(raw_type: str | None) -> str:
    t = (raw_type or "bar").strip().lower()
    if any(k in t for k in ("hist", "frekans")):
        return "histogram"
    if any(k in t for k in ("scatter", "dagilim", "dağılım", "nokta")):
        return "scatter"
    if any(k in t for k in ("pie", "pasta", "donut", "oran")):
        return "pie"
    if any(k in t for k in ("area", "alan", "trend")):
        return "area"
    if any(k in t for k in ("line", "cizgi", "çizgi")):
        return "line"
    return "bar"


def build_plotly_chart(df: pd.DataFrame, chart_cfg: dict[str, Any]) -> tuple[go.Figure | None, str]:
    if df is None or df.empty:
        return None, "Tablo"

    ctype = normalize_chart_type(chart_cfg.get("chart_type"))
    title = chart_cfg.get("title") or "Analiz Grafiği"
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]

    x_col = chart_cfg.get("x_col") if chart_cfg.get("x_col") in df.columns else None
    y_col = chart_cfg.get("y_col") if chart_cfg.get("y_col") in df.columns else None

    # Tek sütunlu sayısal sonuç varsa otomatik histograma dön
    if len(df.columns) == 1:
        x_col = df.columns[0]
        ctype = "histogram"
    else:
        if ctype == "histogram":
            x_col = x_col or (num_cols[0] if num_cols else df.columns[0])
        elif ctype == "scatter":
            if len(num_cols) >= 2:
                x_col = x_col if x_col in num_cols else num_cols[0]
                y_col = y_col if (y_col in num_cols and y_col != x_col) else num_cols[1]
            else:
                ctype = "bar"
                x_col = x_col or (cat_cols[0] if cat_cols else df.columns[0])
                y_col = y_col or (num_cols[0] if num_cols else df.columns[1])
        else:
            x_col = x_col or (cat_cols[0] if cat_cols else df.columns[0])
            y_col = y_col or (num_cols[0] if num_cols else df.columns[-1])

    if ctype == "histogram":
        fig = px.histogram(
            df,
            x=x_col,
            nbins=20,
            title=title,
            color_discrete_sequence=["#7C5CFF"],
        )
        fig.update_traces(marker=dict(line=dict(color="#38BDF8", width=1)), opacity=0.9)
    elif ctype == "scatter":
        fig = px.scatter(
            df.head(400),
            x=x_col,
            y=y_col,
            title=title,
            color_discrete_sequence=["#38BDF8"],
        )
        fig.update_traces(marker=dict(size=9, opacity=0.82, line=dict(width=1, color="#A855F7")))
    elif ctype == "pie":
        fig = px.pie(
            df.head(10),
            names=x_col,
            values=y_col,
            title=title,
            hole=0.45,
            color_discrete_sequence=NEON_PALETTE,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
    elif ctype in ("area", "line"):
        fig = px.area(df, x=x_col, y=y_col, title=title)
        fig.update_traces(
            line=dict(width=3, color="#38BDF8"),
            fillcolor="rgba(139, 92, 246, 0.28)",
            mode="lines+markers",
            marker=dict(size=6, color="#A855F7", line=dict(width=1.5, color="#38BDF8")),
        )
    else:  # bar
        plot_df = df.head(15).copy()
        fig = px.bar(plot_df, x=x_col, y=y_col, title=title)
        fig.update_traces(
            marker=dict(
                color=plot_df[y_col] if y_col in num_cols else list(range(len(plot_df))),
                colorscale=[[0.0, "#A855F7"], [0.5, "#6366F1"], [1.0, "#38BDF8"]],
                line=dict(width=0),
            ),
            marker_cornerradius=6,
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        title=dict(font=dict(size=15, color="#F8FAFC"), x=0.01),
        margin=dict(l=20, r=16, t=46, b=28),
        height=310,
        xaxis=dict(showgrid=False, zeroline=False, tickfont=dict(color="#94A3B8")),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)", zeroline=False, tickfont=dict(color="#94A3B8")),
        hoverlabel=dict(bgcolor="#1B1F3A", bordercolor="#8B5CF6", font_color="#F8FAFC"),
    )
    return fig, CHART_LABELS_TR.get(ctype, "Çubuk Grafik")


# ---------------------------------------------------------------------------
# 5. LANGGRAPH AJAN İŞ AKIŞI (Plan -> SQL -> DuckDB -> Grafik Seçimi -> Rapor)
# ---------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    question: str
    schema: str
    subtasks: list[dict[str, Any]]
    idx: int
    sql: str
    error: str
    retries: int
    results: list[dict[str, Any]]
    report: str
    logs: list[str]


def build_agent(con: duckdb.DuckDBPyConnection, model_name: str, base_url: str):
    def plan_node(state: AgentState):
        plan = ask_structured(
            AnalysisPlan,
            f"Şema:\n{state['schema']}\n\n"
            f"Kullanıcı sorusunu 1 ile 3 arası bağımsız SQL analiz görevine böl:\n{state['question']}\n"
            "Her görev için en uygun grafik tipini seç: "
            "sıralama/karşılaştırma -> bar, oransal paylaşım -> pie, iki sayısal ilişki -> scatter, "
            "tek sayısal değişkenin frekans dağılımı -> histogram, zaman/sıra trendi -> area.",
            model_name=model_name,
            base_url=base_url,
        )
        tasks = [t.model_dump() for t in plan.subtasks[:3]]
        logs = list(state.get("logs", [])) + [f"Analiz planı oluşturuldu ({len(tasks)} adım)."]
        return {"subtasks": tasks, "idx": 0, "results": [], "retries": 0, "error": "", "logs": logs}

    def sql_node(state: AgentState):
        task = state["subtasks"][state["idx"]]
        err_note = f"\nÖnceki SQL hatası (düzelt): {state['error']}" if state.get("error") else ""
        ctype = normalize_chart_type(task.get("chart_type"))
        extra_hint = ""
        if ctype == "histogram":
            extra_hint = "Histogram için tek bir sayısal sütunun ham değerlerini döndür (ör. SELECT puan FROM veri WHERE puan > 0 LIMIT 1000)."
        elif ctype == "scatter":
            extra_hint = "Dağılım grafiği için 2 sayısal sütunu birlikte döndür (LIMIT 400)."

        out = ask_structured(
            SQLQuery,
            f"Şema:\n{state['schema']}\n"
            f"Görev: {task['title']} — {task['objective']}\n"
            f"Hedef Grafik: {ctype}\n{extra_hint}{err_note}\n"
            "DuckDB uyumlu, yalnızca SELECT veya WITH ile başlayan tek bir SQL sorgusu yaz. "
            "Tablo adı `veri` olacak ve yalnızca şemadaki gerçek sütun adlarını kullan.",
            model_name=model_name,
            base_url=base_url,
        )
        return {"sql": out.sql}

    def exec_node(state: AgentState):
        task = state["subtasks"][state["idx"]]
        res_df, err = run_safe_sql(con, state["sql"])
        logs = list(state.get("logs", []))
        if err:
            retries = state.get("retries", 0) + 1
            logs.append(f"[{task['title']}] SQL hatası (deneme {retries}): {err}")
            return {"error": err, "retries": retries, "logs": logs}

        chart = ask_structured(
            ChartConfig,
            f"Görev: {task['title']} | Planlanan Grafik: {task.get('chart_type', 'bar')}\n"
            f"Dönen Sütunlar: {list(res_df.columns)}\n"
            f"Örnek Veri:\n{res_df.head(5).to_csv(index=False)}\n"
            "En uygun grafik tipini seç (bar, pie, scatter, histogram, area). "
            "x_col ve y_col değerleri yukarıdaki gerçek sütun adlarıyla birebir aynı olmalı.",
            model_name=model_name,
            base_url=base_url,
        )
        items = list(state.get("results", []))
        items.append(
            {
                "title": task["title"],
                "sql": state["sql"],
                "df": res_df,
                "chart": chart.model_dump(),
            }
        )
        logs.append(f"[{task['title']}] çalıştırıldı ({len(res_df)} satır) → {chart.chart_type} grafiği seçildi.")
        return {"results": items, "idx": state["idx"] + 1, "retries": 0, "error": "", "logs": logs}

    def report_node(state: AgentState):
        evidence = "\n\n".join(
            f"### {r['title']}\nSQL: {r['sql']}\n{r['df'].head(15).to_markdown(index=False)}"
            for r in state["results"]
        )
        report = call_qwen(
            f"Soru: {state['question']}\n\n"
            f"Aşağıdaki doğrulanmış DuckDB sonuçlarına dayanarak kısa, net ve içgörülü bir Türkçe analiz raporu yaz:\n\n{evidence}",
            model_name=model_name,
            base_url=base_url,
            temperature=0.2,
            as_json=False,
        )
        logs = list(state.get("logs", [])) + ["Türkçe rapor ve SQL özeti hazırlandı."]
        return {"report": report, "logs": logs}

    def route_after_exec(state: AgentState):
        if state.get("error"):
            if state.get("retries", 0) < 3:
                return "sql_node"
            # 3 denemede de hata olursa sonraki göreve geç
            if state.get("idx", 0) + 1 < len(state.get("subtasks", [])):
                return "report_node"
            return "report_node"
        if state.get("idx", 0) < len(state.get("subtasks", [])):
            return "sql_node"
        return "report_node"

    builder = StateGraph(AgentState)
    builder.add_node("plan_node", plan_node)
    builder.add_node("sql_node", sql_node)
    builder.add_node("exec_node", exec_node)
    builder.add_node("report_node", report_node)

    builder.add_edge(START, "plan_node")
    builder.add_edge("plan_node", "sql_node")
    builder.add_edge("sql_node", "exec_node")
    builder.add_conditional_edges("exec_node", route_after_exec, {"sql_node": "sql_node", "report_node": "report_node"})
    builder.add_edge("report_node", END)
    return builder.compile()


# ---------------------------------------------------------------------------
# 6. SESSION STATE BAŞLATMA
# ---------------------------------------------------------------------------
for key, default in [
    ("con", None),
    ("df", None),
    ("schema_text", ""),
    ("file_name", ""),
    ("file_sig", ""),
    ("messages", []),
    ("latest_results", []),
    ("pending_prompt", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------------
# 7. SIDEBAR (Veri Yükleme + Ollama Ayarları + Hızlı Örnek Sorular)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧭 DataPilot")
    st.caption("Qwen3 8B · LangGraph · DuckDB · Plotly")

    st.markdown("### 1. Veri Seti Yükle")
    uploaded = st.file_uploader(
        "CSV veya Excel dosyanı yükle",
        type=["csv", "xlsx", "xls"],
        help="Sütun adları otomatik olarak SQL uyumlu hale getirilir ve salt okunur DuckDB'ye yüklenir.",
    )
    if uploaded is not None:
        sig = f"{uploaded.name}_{uploaded.size}"
        if st.session_state.file_sig != sig:
            try:
                con, df, schema_text = load_uploaded_file(uploaded.name, uploaded.getvalue())
                st.session_state.con = con
                st.session_state.df = df
                st.session_state.schema_text = schema_text
                st.session_state.file_name = uploaded.name
                st.session_state.file_sig = sig
                st.session_state.messages = []
                st.session_state.latest_results = []
                st.success(f"`{uploaded.name}` yüklendi ({len(df):,} satır).")
            except Exception as exc:
                st.error(f"Dosya okunamadı: {exc}")

    st.markdown("### 2. Ollama Model Ayarları")
    model_name = st.text_input("Model Adı", value="qwen3:8b")
    base_url = st.text_input("Ollama URL", value="http://localhost:11434")

    if st.session_state.df is not None:
        st.markdown("### 3. Hızlı Örnek Analizler")
        quick_queries = [
            "Veri setini özetle: en yüksek değerli ilk 10 kaydı çubuk grafikle, kategori paylarını pasta grafikle göster.",
            "Sayısal sütunlardan birinin frekans dağılımını histogram ile, iki sayısal sütun arasındaki ilişkiyi dağılım grafiği (scatter) ile analiz et.",
        ]
        for q in quick_queries:
            if st.button(q[:58] + "...", use_container_width=True):
                st.session_state.pending_prompt = q

    if st.button("🗑️ Sohbeti Temizle", use_container_width=True):
        st.session_state.messages = []
        st.session_state.latest_results = []
        st.rerun()


# ---------------------------------------------------------------------------
# 8. ANA 2 SÜTUNLU ARAYÜZ (Sol: AI Sohbet + SQL | Sağ: Grafikler + Veri Önizleme)
# ---------------------------------------------------------------------------
col_chat, col_viz = st.columns([1.05, 1.35], gap="large")

with col_chat:
    st.markdown(
        """
        <div class="dp-panel" style="padding: 8px 12px 14px 12px;">
            <div class="dp-window-bar">
                <span class="dp-dot dp-dot-red"></span>
                <span class="dp-dot dp-dot-yellow"></span>
                <span class="dp-dot dp-dot-green"></span>
            </div>
            <div class="dp-assistant-header">
                <div class="dp-assistant-title">
                    <span class="dp-icon-badge">🗄️</span>
                    <span>Data Assistant</span>
                </div>
                <span class="dp-pill">qwen3:8b · DuckDB</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    chat_box = st.container(height=560)
    with chat_box:
        if st.session_state.df is None:
            st.info("Başlamak için sol menüden kendi CSV veya Excel veri setini yükle.")
        elif not st.session_state.messages:
            st.info(
                f"`{st.session_state.file_name}` yüklendi ({len(st.session_state.df):,} satır, "
                f"{len(st.session_state.df.columns)} sütun). Aşağıya analiz isteğini Türkçe yazabilirsin."
            )

        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f'<div class="dp-user-bubble">{msg["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="dp-ai-box">', unsafe_allow_html=True)
                st.markdown(msg["content"])

                # Sonda her analiz adımının SQL sorgusunu ve Pandas kodunu göster
                if msg.get("results"):
                    st.markdown("##### 🧾 Üretilen SQL Sorguları")
                    for r in msg["results"]:
                        st.caption(f"**{r['title']}**")
                        st.code(r["sql"], language="sql")
                    with st.expander("🐍 Pandas / DuckDB Çalıştırma Kodu", expanded=False):
                        first_sql = msg["results"][0]["sql"]
                        st.code(
                            "import duckdb\n"
                            f'df = con.execute("""\n{first_sql}\n""").fetchdf()',
                            language="python",
                        )

                if msg.get("logs"):
                    with st.expander("⚙️ Ajan Adımları", expanded=False):
                        for line in msg["logs"]:
                            st.caption(f"• {line}")
                st.markdown("</div>", unsafe_allow_html=True)

    user_prompt = st.chat_input("Veri setin hakkında bir soru sor... (örn. En yüksek puanlı 10 restoranı ve mutfak dağılımını göster)")
    active_prompt = user_prompt or st.session_state.pending_prompt
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if active_prompt:
        if st.session_state.con is None:
            st.warning("Önce sol menüden bir CSV veya Excel dosyası yüklemelisin.")
        else:
            st.session_state.messages.append({"role": "user", "content": active_prompt})
            with st.status(f"DataPilot ({model_name}) analiz ediyor...", expanded=True) as status:
                try:
                    agent = build_agent(st.session_state.con, model_name=model_name, base_url=base_url)
                    out = agent.invoke(
                        {
                            "question": active_prompt,
                            "schema": st.session_state.schema_text,
                            "logs": [],
                        }
                    )
                    for step in out.get("logs", []):
                        st.write(f"✓ {step}")
                    status.update(label="Analiz tamamlandı!", state="complete", expanded=False)

                    st.session_state.latest_results = out.get("results", [])
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": out.get("report", "Rapor oluşturulamadı."),
                            "results": out.get("results", []),
                            "logs": out.get("logs", []),
                        }
                    )
                    st.rerun()
                except Exception as exc:
                    status.update(label="Hata oluştu", state="error")
                    st.error(f"Ajan çalıştırılırken hata oluştu: {exc}")


with col_viz:
    results = st.session_state.latest_results
    if results:
        for i, r in enumerate(results):
            fig, chart_label = build_plotly_chart(r["df"], r["chart"])
            st.markdown(
                f'<div class="dp-panel">'
                f'<div class="dp-card-title"><span>{r["title"]}</span>'
                f'<span class="dp-chart-tag">{chart_label}</span></div>',
                unsafe_allow_html=True,
            )
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True, key=f"viz_{i}")
            else:
                st.dataframe(r["df"], use_container_width=True, height=220)
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown('<div class="dp-panel">', unsafe_allow_html=True)
        st.markdown("#### 📊 Dinamik Grafikler")
        st.caption(
            "Sol taraftaki sohbetten bir soru sorduğunda ajan her analiz adımı için en uygun grafik türünü "
            "(Çubuk, Pasta, Dağılım, Histogram veya Trend) otomatik seçip burada görselleştirecek."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # Sağ alt kart: Veri Önizleme (Pandas) & Şema & Sorgu Sonuçları
    if st.session_state.df is not None:
        st.markdown('<div class="dp-panel">', unsafe_allow_html=True)
        t_preview, t_schema, t_sql_df = st.tabs(
            ["📋 Veri Önizleme (Pandas)", "🧬 Sütun Şeması", "🔍 Son Sorgu Tabloları"]
        )
        with t_preview:
            st.dataframe(st.session_state.df.head(50), use_container_width=True, height=240)
        with t_schema:
            schema_rows = [
                {
                    "Sütun": c,
                    "Veri Tipi": str(st.session_state.df[c].dtype),
                    "Eksik (Null)": int(st.session_state.df[c].isna().sum()),
                    "Tekil Değer": int(st.session_state.df[c].nunique()),
                }
                for c in st.session_state.df.columns
            ]
            st.dataframe(pd.DataFrame(schema_rows), use_container_width=True, height=240)
        with t_sql_df:
            if results:
                for r in results:
                    st.markdown(f"**{r['title']}** ({len(r['df'])} satır)")
                    st.dataframe(r["df"], use_container_width=True, height=180)
            else:
                st.caption("Henüz çalıştırılmış bir sorgu yok.")
        st.markdown("</div>", unsafe_allow_html=True)