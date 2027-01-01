import sqlite3
from datetime import datetime
import pandas as pd
import streamlit as st

DB_PATH = "data/upi_sentinel.db"

st.set_page_config(page_title="UPI Sentinel", page_icon="🛡️", layout="wide")


def load_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM final_scored_transactions", conn)
    conn.close()
    return df


def save_feedback(tx_id, decision, notes=""):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_id TEXT,
            decision TEXT,
            notes TEXT,
            created_at TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO feedback (transaction_id, decision, notes, created_at) VALUES (?, ?, ?, ?)",
        (tx_id, decision, notes, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()


def load_feedback():
    conn = sqlite3.connect(DB_PATH)
    try:
        fb = pd.read_sql("SELECT * FROM feedback ORDER BY id DESC", conn)
    except Exception:
        fb = pd.DataFrame(columns=["transaction_id", "decision", "notes", "created_at"])
    conn.close()
    return fb


st.title("🛡️ UPI Sentinel — Real-Time Fraud Detection Dashboard")
st.caption("Hybrid Engine: Rule-Based Checks + Isolation Forest ML + Mule-Account Detection (SQLite Prototype)")

df = load_data()

# --- Top KPI Metrics ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Transactions", len(df))
c2.metric("HIGH Risk Alerts", int((df["final_risk_level"] == "HIGH").sum()))
c3.metric("MEDIUM Risk Alerts", int((df["final_risk_level"] == "MEDIUM").sum()))
c4.metric("Mule-Flagged Txns", int((df["is_mule_flag"] == 1).sum()))

st.divider()

tab1, tab2, tab3 = st.tabs([
    "🚨 Alerts & Mule Ring",
    "🧪 Live Simulator",
    "✅ Investigator Feedback",
])

# --- TAB 1: ALERTS & MULE RING ---
with tab1:
    st.subheader("Transaction Alerts")
    risk_filter = st.multiselect(
        "Filter by Risk Level",
        ["HIGH", "MEDIUM", "LOW"],
        default=["HIGH", "MEDIUM"],
    )
    filtered = df[df["final_risk_level"].isin(risk_filter)]
    st.dataframe(
        filtered[[
            "transaction_id", "user_id", "beneficiary_id", "amount",
            "final_risk_score", "final_risk_level", "is_mule_flag", "final_reasons"
        ]].sort_values("final_risk_score", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Suspected Mule-Account Transfers")
    mule_df = df[df["is_mule_flag"] == 1]
    if not mule_df.empty:
        st.dataframe(
            mule_df[[
                "transaction_id", "timestamp", "user_id", "beneficiary_id",
                "amount", "final_risk_score", "final_reasons"
            ]].sort_values("timestamp"),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No mule-account transfers found.")

# --- TAB 2: LIVE SIMULATOR ---
with tab2:
    st.subheader("Simulate an Incoming UPI Transaction")
    col_a, col_b = st.columns(2)
    with col_a:
        sim_amount = st.number_input("Amount (₹)", min_value=1.0, max_value=200000.0, value=45000.0, step=500.0)
        sim_hour = st.slider("Hour of Day (0 = Midnight, 23 = 11 PM)", 0, 23, 2)
        sim_velocity = st.number_input("Transactions in Last 60 Min", min_value=0, max_value=20, value=3)
    with col_b:
        sim_new_device = st.checkbox("New / Unrecognized Device", value=True)
        sim_new_ben = st.checkbox("First-Time Beneficiary", value=True)
        sim_loc_change = st.checkbox("Unusual Location / City Change", value=True)

    if st.button("Score Transaction", type="primary"):
        score = 0
        reasons = []
        if sim_velocity >= 2:
            score += 25
            reasons.append(f"High velocity ({sim_velocity + 1} txns in 60 min)")
        if sim_amount > 15000:
            score += 30
            reasons.append(f"High transaction amount (₹{sim_amount:,.0f})")
        if sim_new_device:
            score += 25
            reasons.append("New/unrecognized device")
        if sim_new_ben:
            score += 15
            reasons.append("First-time beneficiary")
        if sim_hour in [23, 0, 1, 2, 3, 4]:
            score += 15
            reasons.append(f"Late-night transaction ({sim_hour}:00 hrs)")
        if sim_loc_change:
            score += 15
            reasons.append("Unusual location")

        score = min(score, 100)
        level = "HIGH" if score >= 60 else "MEDIUM" if score >= 30 else "LOW"

        if level == "HIGH":
            st.error(f"**Risk Score: {score}/100 — {level} RISK (Block / Escalate)**")
        elif level == "MEDIUM":
            st.warning(f"**Risk Score: {score}/100 — {level} RISK (Step-Up OTP Check)**")
        else:
            st.success(f"**Risk Score: {score}/100 — {level} RISK (Approve)**")

        st.write("**Reasons:**", "; ".join(reasons) if reasons else "Normal behavior")

# --- TAB 3: INVESTIGATOR FEEDBACK LOOP ---
with tab3:
    st.subheader("Adaptive Learning — Confirm Fraud / Mark Safe")
    high_txns = df[df["final_risk_level"].isin(["HIGH", "MEDIUM"])]["transaction_id"].tolist()

    selected_tx = st.selectbox("Select Flagged Transaction", high_txns)
    row_info = df[df["transaction_id"] == selected_tx].iloc[0]
    st.write(
        f"**User:** `{row_info['user_id']}` → **Beneficiary:** `{row_info['beneficiary_id']}` | "
        f"**Amount:** ₹{row_info['amount']:,.2f} | **Score:** {row_info['final_risk_score']}/100"
    )
    st.write(f"**Reasons:** {row_info['final_reasons']}")
    notes = st.text_input("Optional Investigator Notes", placeholder="e.g., Confirmed with customer on call")

    b1, b2 = st.columns(2)
    if b1.button("🚨 Confirm Fraud", use_container_width=True):
        save_feedback(selected_tx, "CONFIRMED_FRAUD", notes)
        st.success(f"Saved CONFIRMED_FRAUD for {selected_tx} to SQLite!")
    if b2.button("✅ Mark Safe", use_container_width=True):
        save_feedback(selected_tx, "SAFE", notes)
        st.info(f"Saved SAFE for {selected_tx} to SQLite!")

    st.markdown("#### Saved Feedback History (SQLite)")
    st.dataframe(load_feedback(), use_container_width=True, hide_index=True)