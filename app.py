from pathlib import Path
import sys
import hashlib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from engines.valuepilot_engine import run_valuepilot, REQUIRED_COLUMNS
from engines.cohortiq_engine import run_cohortiq, REQUIRED_COLUMNS as COHORT_REQUIRED_COLUMNS
from utils.data_quality import inspect_upload
from utils.plotting import plotly_safe_matrix

st.set_page_config(page_title="CustomerGrowth Intelligence", page_icon="📈", layout="wide")

@st.cache_data(show_spinner="Running the original CohortIQ methodology…")
def cached_cohort_analysis(df: pd.DataFrame, source_key: str):
    return run_cohortiq(df)

def render_cohortiq(raw: pd.DataFrame, source_label: str, source_key: str):
    st.title("CohortIQ")
    st.caption("Customer Retention, Cohort Performance & RFM Segmentation")
    st.markdown(f"**Data source:** `{source_label}`")
    try:
        result = cached_cohort_analysis(raw, source_key)
    except Exception as exc:
        st.error("CohortIQ could not run on the selected data.")
        st.warning(str(exc))
        st.info("The selected source remains active. Check the required columns and data quality; no demo data is substituted.")
        st.stop()
    a = result["audit"]
    st.success("COHORTIQ ANALYSIS READY")
    st.caption(f"All-country transaction analysis · {a['date_min'][:10]} to {a['date_max'][:10]} · unobserved cohort periods remain blank")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Customers",f"{a['unique_customers']:,}")
    c2.metric("Clean transactions",f"{a['retained_rows']:,}")
    c3.metric("Invoices",f"{a['unique_invoices']:,}")
    c4.metric("Observed revenue",f"{a['total_revenue']:,.2f}")
    with st.expander("Data cleaning audit", expanded=False):
        st.write({k:v for k,v in a.items() if k not in ("total_revenue",)})
        st.dataframe(result["cleaning_report"],use_container_width=True,hide_index=True)
        st.caption("The notebook removes missing required values, exact duplicates, non-positive quantities, negative prices and five named service descriptions. Zero-price rows are retained.")
    tab1,tab2,tab3,tab4=st.tabs(["Cohort retention","Cohort revenue","RFM segments","Customer clusters & exports"])
    with tab1:
        retention=result["retention"]
        st.subheader("Monthly customer retention (%)")
        st.caption("Each cell is active distinct customers divided by the cohort's month-zero customer count. Blank cells indicate unobserved periods, not zero retention.")
        st.dataframe(retention.round(1),use_container_width=True)
        fig=px.imshow(plotly_safe_matrix(retention),aspect="auto",color_continuous_scale="YlGnBu",zmin=0,zmax=100,labels={"x":"Months since first purchase","y":"Cohort month","color":"Retention %"},title="Customer retention by cohort")
        st.plotly_chart(fig,use_container_width=True)
        st.download_button("Download retention matrix (CSV)",retention.to_csv().encode("utf-8-sig"),"cohortiq_retention.csv","text/csv")
    with tab2:
        rev=result["revenue"]; active=result["active_customers"]; rpc=result["revenue_per_active_customer"]
        l,r=st.columns(2)
        with l:
            st.subheader("Cohort revenue")
            st.dataframe(rev.round(2),use_container_width=True)
            fig=px.imshow(plotly_safe_matrix(rev),aspect="auto",color_continuous_scale="OrRd",labels={"x":"Months since first purchase","y":"Cohort month","color":"Revenue"},title="Monthly revenue by customer cohort")
            st.plotly_chart(fig,use_container_width=True)
        with r:
            st.subheader("Revenue per active customer")
            st.dataframe(rpc.round(2),use_container_width=True)
            fig=px.imshow(plotly_safe_matrix(rpc),aspect="auto",color_continuous_scale="YlGnBu",labels={"x":"Months since first purchase","y":"Cohort month","color":"Revenue / active customer"},title="Revenue per active customer")
            st.plotly_chart(fig,use_container_width=True)
        st.download_button("Download cohort revenue matrix (CSV)",rev.to_csv().encode("utf-8-sig"),"cohortiq_revenue.csv","text/csv")
        st.download_button("Download active customer matrix (CSV)",active.to_csv().encode("utf-8-sig"),"cohortiq_active_customers.csv","text/csv")
        st.download_button("Download revenue per active customer (CSV)",rpc.to_csv().encode("utf-8-sig"),"cohortiq_revenue_per_active_customer.csv","text/csv")
    with tab3:
        rfm=result["rfm"].copy(); summary=result["segment_summary"]
        st.subheader("RFM customer segments")
        st.caption("Percentile-based R, F and M scores range from 1 to 4. Segment rules are those in the supplied notebook.")
        segs=sorted(rfm["RFM_Segment"].dropna().unique().tolist())
        selected=st.multiselect("Show segments",segs,default=segs,key="cohort_segments")
        view=rfm[rfm["RFM_Segment"].isin(selected)].copy()
        x,y=st.columns(2)
        x.metric("Customers in selection",f"{view.CustomerID.nunique():,}")
        y.metric("Revenue in selection",f"{view.Monetary.sum():,.2f}")
        st.dataframe(summary,use_container_width=True)
        playbook = {
            "Champions": ("Protect loyalty with recognition, early access or referral tests.", "Repeat purchase rate, referral rate and incremental revenue."),
            "Loyal Customers": ("Test cross-sell, replenishment reminders or loyalty milestones.", "Repeat order rate and incremental basket revenue."),
            "Recent Customers": ("Test a second-purchase journey and product education.", "Second purchase conversion within a defined period."),
            "At Risk - High Value": ("Prioritize a personalized win-back message; use a holdout group.", "Reactivation rate and incremental revenue versus holdout."),
            "At Risk - Loyal": ("Test a low-friction re-engagement or replenishment reminder.", "Return purchase rate and time to next order."),
            "Needs Attention": ("Use low-cost, relevant reminders; avoid expensive incentives without evidence.", "Reactivation cost and incremental contribution (if margin data is available)."),
        }
        playbook_rows=[]
        for seg_name,row in summary.iterrows():
            action,kpi=playbook.get(seg_name,("Review customer behavior before choosing an action.","Measure incremental repeat purchase activity."))
            playbook_rows.append({"RFM segment":seg_name,"Customers":int(row["Customers"]),"Evidence revenue share (%)":row["RevenueSharePct"],"Suggested test":action,"KPI":kpi})
        st.subheader("Evidence-led campaign hypotheses")
        st.dataframe(pd.DataFrame(playbook_rows),use_container_width=True,hide_index=True)
        st.caption("These are hypotheses based on observed purchase behavior, not causal recommendations. Use randomized holdouts where possible; revenue is not profit.")
        fig=px.bar(summary.reset_index(),x="RFM_Segment",y="RevenueSharePct",title="Revenue contribution by RFM segment",labels={"RevenueSharePct":"Revenue share (%)"})
        st.plotly_chart(fig,use_container_width=True)
        st.dataframe(view.sort_values("Monetary",ascending=False)[["CustomerID","Recency","Frequency","Monetary","R_Score","F_Score","M_Score","RFM_Score","RFM_Segment"]].head(500),use_container_width=True,hide_index=True)
        st.download_button("Download RFM customer table (CSV)",view.to_csv(index=False).encode("utf-8-sig"),"cohortiq_customer_rfm.csv","text/csv")
        st.download_button("Download RFM segment summary (CSV)",summary.to_csv().encode("utf-8-sig"),"cohortiq_rfm_segments.csv","text/csv")
    with tab4:
        st.subheader("Exploratory K-Means customer clusters")
        meta=result["metadata"]
        m1,m2,m3=st.columns(3); m1.metric("Selected K",meta["selected_k"]); m2.metric("Silhouette score",f"{meta['selected_silhouette']:.4f}"); m3.metric("RFM segments",meta["segment_count"])
        st.caption("The notebook applies log1p to Recency/Frequency/Monetary, standardizes the values, evaluates K=2 through min(8, customers−1), and selects the highest silhouette score. Cluster numbers are arbitrary.")
        st.dataframe(result["model_evaluation"],use_container_width=True,hide_index=True)
        st.dataframe(result["cluster_summary"],use_container_width=True)
        fig=px.scatter(rfm.sample(min(3000,len(rfm)),random_state=42),x="Recency",y="Monetary",color="Cluster",hover_data=["CustomerID","Frequency","RFM_Segment"],title="Customer clusters: recency vs monetary revenue")
        fig.update_yaxes(type="log")
        st.plotly_chart(fig,use_container_width=True)
        st.download_button("Download cluster summary (CSV)",result["cluster_summary"].to_csv().encode("utf-8-sig"),"cohortiq_cluster_summary.csv","text/csv")
        st.download_button("Download K-Means evaluation (CSV)",result["model_evaluation"].to_csv(index=False).encode("utf-8-sig"),"cohortiq_cluster_evaluation.csv","text/csv")
        st.download_button("Download cleaning report (CSV)",result["cleaning_report"].to_csv(index=False).encode("utf-8-sig"),"cohortiq_cleaning_report.csv","text/csv")
    st.info("Interpretation boundary: this is purchase-activity retention in a non-subscription retail dataset. It is not SaaS logo churn, subscription retention, GRR, NRR or revenue retention rate. Cohort revenue is transaction revenue, not profit.")
    st.caption("CohortIQ uses all countries and the first worksheet supplied to the notebook. It does not combine workbook sheets automatically.")


@st.cache_data(show_spinner="Loading the original project demo data…")
def load_demo():
    return pd.read_csv(
        ROOT / "data" / "demo" / "online_retail_II_sample.csv.gz",
        compression="gzip"
    )

@st.cache_data(show_spinner="Processing customer value and training the classification models…")
def cached_analysis(df: pd.DataFrame, source_key: str):
    # source_key participates in cache identity so client and demo calculations cannot share entries.
    return run_valuepilot(df)

if "source_mode" not in st.session_state: st.session_state.source_mode = "demo"
if "client_df" not in st.session_state: st.session_state.client_df = None
if "client_name" not in st.session_state: st.session_state.client_name = None

st.markdown("<style>.block-container{padding-top:1.7rem;padding-bottom:2rem}.metric-card{background:#111827;border:1px solid #273449;padding:16px;border-radius:12px}.small-note{color:#8291a7;font-size:.85rem}</style>", unsafe_allow_html=True)
st.title("CustomerGrowth Intelligence")
st.caption("Customer Value, Retention & Marketing Intelligence")

# Product introduction video. Place the normal-speed (1.0x) MP4 in assets/demo.mp4.
VIDEO_PATH = ROOT / "assets" / "demo.mp4"

st.subheader("Watch the Product Demo")
st.caption("A short walkthrough of the platform using demonstration data.")
if VIDEO_PATH.is_file():
    st.video(str(VIDEO_PATH))
else:
    st.info("The product demo video will appear here when assets/demo.mp4 is added to the project.")

st.divider()

with st.sidebar:
    st.header("Workspace")
    selected_module = st.radio("Intelligence module", ["ValuePilot", "CohortIQ"], horizontal=False)
    st.caption("ValuePilot: customer value classification · CohortIQ: retention, cohort and RFM analysis")
    mode = st.radio("Data source", ["Demo Mode", "Client Data Mode"], index=0 if st.session_state.source_mode == "demo" else 1)
    if mode == "Client Data Mode":
        uploaded = st.file_uploader("Upload client transactions", type=["csv", "xlsx", "xls"], help="Expected schema follows the original Online Retail transaction structure.")
        if uploaded is not None:
            try:
                client = pd.read_csv(uploaded) if uploaded.name.lower().endswith('.csv') else pd.read_excel(uploaded)
                st.session_state.client_df = client
                st.session_state.client_name = uploaded.name
                st.session_state.source_mode = "client"
            except Exception as e:
                st.error(f"Could not read the uploaded file: {e}")
        if st.session_state.client_df is not None:
            st.success(f"Loaded: {st.session_state.client_name}")
            if st.button("Explore Demo Version", use_container_width=True):
                st.session_state.source_mode = "demo"; st.session_state.client_df = None; st.session_state.client_name = None
                cached_analysis.clear()
                st.rerun()
        else:
            st.info("Upload a transaction file to enter Client Data Mode. No demo data is substituted for an upload.")
    else:
        st.session_state.source_mode = "demo"
        st.caption("Original project demo data · Online Retail II · first worksheet")
    st.divider()
    if st.button("Reset Workspace", use_container_width=True):
        st.session_state.confirm_reset = True
    if st.session_state.get("confirm_reset"):
        st.warning("Clear the current upload and return to Demo Mode?")
        c1,c2=st.columns(2)
        if c1.button("Confirm reset"): 
            st.session_state.client_df=None; st.session_state.client_name=None; st.session_state.source_mode="demo"; st.session_state.confirm_reset=False; cached_analysis.clear(); st.rerun()
        if c2.button("Cancel"): st.session_state.confirm_reset=False; st.rerun()

source = st.session_state.source_mode
if source == "client" and st.session_state.client_df is not None:
    selected_raw = st.session_state.client_df
    selected_source_label = "CLIENT DATA"
    selected_digest = hashlib.sha256(pd.util.hash_pandas_object(selected_raw, index=True).values.tobytes()).hexdigest()
    selected_source_key = "client:" + str(st.session_state.client_name) + ":" + selected_digest
else:
    selected_raw = load_demo()
    selected_source_label = "ORIGINAL PROJECT DEMO DATA"
    selected_source_key = "original-demo:online-retail-ii:2009-2010"
if selected_module == "CohortIQ":
    if mode == "Client Data Mode" and st.session_state.client_df is None:
        st.title("CohortIQ")
        st.info("Client Data Mode is selected. Upload a transaction file to continue. Demo data will not be loaded automatically.")
        st.stop()
    render_cohortiq(selected_raw, selected_source_label, selected_source_key)
    st.stop()
if mode == "Client Data Mode" and st.session_state.client_df is None:
    st.info("Client Data Mode is selected. Upload a CSV or Excel transaction file to continue. Demo data will not be loaded automatically.")
    st.stop()
if source == "client" and st.session_state.client_df is not None:
    raw = st.session_state.client_df
    source_label = "CLIENT DATA"
    digest = hashlib.sha256(pd.util.hash_pandas_object(raw, index=True).values.tobytes()).hexdigest()
    source_key = "client:" + str(st.session_state.client_name) + ":" + digest
else:
    raw = load_demo()
    source_label = "ORIGINAL PROJECT DEMO DATA"
    source_key = "original-demo:online-retail-ii:2009-2010"

st.markdown(f"**Data source:** `{source_label}`")
if source == "client": st.caption("Client results are calculated only from the uploaded file. The application does not automatically fall back to demo data.")

quality = inspect_upload(raw)
with st.expander("Data quality & compatibility", expanded=(source == "client")):
    q1,q2,q3=st.columns(3); q1.metric("Rows received", f"{quality['rows']:,}"); q2.metric("Columns detected", quality['columns']); q3.metric("Duplicate rows", f"{quality['duplicate_rows']:,}")
    st.write("Detected columns:", ", ".join(map(str, raw.columns)))
    if quality['missing_required_columns']:
        st.error("CLIENT DATA PARTIALLY COMPATIBLE — required fields missing: " + ", ".join(quality['missing_required_columns']))
        st.info("The original ValuePilot methodology requires all eight transaction fields. Add the missing fields to enable the analysis. Demo results are not shown in place of client results.")
        st.stop()
    else:
        st.success("Required transaction schema detected. Full compatibility still depends on the original analysis date windows and valid transaction records.")
    st.json(quality)

try:
    result = cached_analysis(raw, source_key)
except Exception as e:
    st.error("ValuePilot could not run on this data.")
    st.warning(str(e))
    st.info("The current data remains selected. Use the separate ‘Explore Demo Version’ action if you want to inspect the original demo dataset.")
    st.stop()

st.success(("CLIENT DATA READY" if result["model_metrics"] is not None else "CLIENT DATA PARTIALLY COMPATIBLE") if source == "client" else "DEMO MODE")
if source == "client" and result["model_metrics"] is None:
    st.warning("Historical customer value and segmentation are available, but predictive classification is disabled: " + result["quality"].get("predictive_classification_unavailable_reason", "required outcome data is unavailable"))
st.caption(f"Original feature window: Mar 1–May 31, 2010 · Future outcome window: Jun 1–Nov 30, 2010 · {result['historical_meta']['customers']:,} modeled customers")

# Filters affect all customer-level views below.
customers = result['customers'].copy()
with st.container(border=True):
    st.subheader("Analysis filters")
    a,b,c,d=st.columns([1.2,1.2,1.3,1.1])
    segments = [x for x in ["Low-Value","Mid-Value","High-Value"] if x in customers['Segment'].astype(str).unique()]
    selected_segments = a.multiselect("Customer segment", segments, default=segments)
    min_rev = float(customers['Revenue'].min()); max_rev=float(customers['Revenue'].max())
    value_range = b.slider("Historical revenue range", min_value=min_rev, max_value=max_rev, value=(min_rev,max_rev)) if max_rev>min_rev else (min_rev,max_rev)
    top_n = c.selectbox("Top customers", [10,25,50,100,250], index=1)
    pred_options = ["All customers"] if result["model_metrics"] is None else ["All customers","Predicted high-value","Other customers"]
    pred_filter = d.selectbox("Predicted group", pred_options)
filtered = customers[customers['Segment'].astype(str).isin(selected_segments) & customers['Revenue'].between(value_range[0],value_range[1])].copy()
if pred_filter == "Predicted high-value": filtered=filtered[filtered['HighValuePrediction']==1]
elif pred_filter == "Other customers": filtered=filtered[filtered['HighValuePrediction']==0]

# Headline metrics are recalculated from the selected customer set.
k1,k2,k3,k4=st.columns(4)
k1.metric("Customers in selection", f"{filtered['Customer ID'].nunique():,}")
k2.metric("Historical feature-window revenue", f"£{filtered['Revenue'].sum():,.0f}")
k3.metric("Average historical customer revenue", f"£{filtered['Revenue'].mean():,.2f}" if len(filtered) else "—")
k4.metric("Predicted high-value customers", f"{int(filtered['HighValuePrediction'].sum()):,}" if len(filtered) and result["model_metrics"] is not None else "Unavailable")
st.caption("Historical revenue is observed transaction revenue in the three-month feature window. The prediction is a binary future-revenue group classification, not monetary CLV.")

tab1,tab2,tab3,tab4=st.tabs(["Value overview","Customer segments","Predictive classification","Marketing actions"])
with tab1:
    left,right=st.columns(2)
    with left:
        fig=px.histogram(filtered,x="Revenue",nbins=35,title="Historical customer revenue distribution",labels={"Revenue":"Historical revenue (£)","count":"Customers"})
        st.plotly_chart(fig,use_container_width=True)
    with right:
        seg=filtered.groupby("Segment",observed=False).agg(Customers=("Customer ID","nunique"),Revenue=("Revenue","sum")).reset_index()
        fig=px.bar(seg,x="Segment",y="Revenue",color="Segment",title="Historical revenue by value segment",labels={"Revenue":"Historical revenue (£)"})
        st.plotly_chart(fig,use_container_width=True)
    top=filtered.nlargest(top_n,"Revenue")
    fig=px.bar(top.sort_values("Revenue"),x="Revenue",y="Customer ID",orientation="h",title=f"Top {min(top_n,len(top))} customers by historical revenue",labels={"Revenue":"Historical revenue (£)","Customer ID":"Customer ID"})
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(filtered.sort_values("Revenue",ascending=False)[["Customer ID","Segment","Recency","Frequency","Revenue","OverallScore","HighValuePrediction","HighValueProbability"]].head(100),use_container_width=True,hide_index=True)
with tab2:
    summary=result['segment_summary'].copy()
    st.dataframe(summary,use_container_width=True,hide_index=True)
    fig=px.scatter(filtered,x="Frequency",y="Revenue",color="Segment",size="OverallScore",hover_data=["Customer ID","Recency"],title="Customer frequency vs historical revenue")
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Segments follow the original OverallScore bins: 0–3 Low-Value, 4–6 Mid-Value, 7–9 High-Value.")
with tab3:
    m=result['model_metrics']
    if m is None:
        st.info("Predictive classification is unavailable for this upload. Historical segmentation remains available. The original future outcome window (June–November 2010) and sufficient target classes are required for the notebook model.")
    else:
        p1,p2,p3,p4=st.columns(4)
        p1.metric("Selected model",m['selected_model']); p2.metric("Cross-validation F1",f"{m['cv_f1']:.3f}"); p3.metric("Test F1",f"{m['test_f1']:.3f}"); p4.metric("Test ROC-AUC",f"{m['test_roc_auc']:.3f}" if m['test_roc_auc'] is not None else "—")
        st.warning("Interpretation: the model classifies customers into the highest of three clusters formed from observed future-period revenue. It does not estimate a monetary lifetime value. These are in-sample historical project results, not a guarantee of future performance on new businesses.")
        st.write("Model evaluation note:",m['model_evaluation_note'])
        st.dataframe(result['feature_importance'],use_container_width=True,hide_index=True)
        cm=pd.DataFrame(m['confusion_matrix'],index=["Actual other","Actual high-value"],columns=["Predicted other","Predicted high-value"])
        st.dataframe(cm,use_container_width=True)
with tab4:
    high=filtered[filtered['Segment'].astype(str)=="High-Value"]
    at_risk=filtered[(filtered['Segment'].astype(str)=="High-Value") & (filtered['RecencyCluster']==0)]
    if len(high):
        st.markdown("**Protect the historically highest-value segment**")
        st.write(f"Evidence: {len(high):,} selected customers are classified as High-Value by the original historical score. Their mean feature-window revenue is £{high['Revenue'].mean():,.2f}.")
        st.write("Action to test: design a loyalty or early-access campaign for this group.")
        st.write("KPI: repeat purchase rate and subsequent customer revenue.")
        st.caption("Limitation: historical revenue does not establish profitability or prove that a loyalty offer will cause incremental purchases.")
    if len(at_risk):
        st.markdown("**Review recency among high-value customers**")
        st.write(f"Evidence: {len(at_risk):,} high-value customers belong to the highest-recency K-Means cluster in the original scoring methodology.")
        st.write("Action to test: prioritize a re-engagement message and compare response with a holdout group.")
        st.write("KPI: reactivation rate and incremental revenue versus holdout.")
        st.caption("Limitation: high recency is an observed historical behavior signal, not proof of churn or a causal reason for non-purchase.")
    st.info("Acquisition-channel, CAC, profit, margin and monetary predictive CLV recommendations are unavailable because the original project data and methodology do not support them.")

st.divider()
st.subheader("Reports & exports")
methodology_label = "Original ValuePilot CLV notebook: UK transactions; Mar-May 2010 RFM-style KMeans scoring; Jun-Nov 2010 future revenue clustering and binary classification."
export_cols=["Customer ID","Segment","Recency","Frequency","Revenue","RecencyCluster","FrequencyCluster","RevenueCluster","OverallScore","m6_Revenue","LTVCluster","HighValuePrediction","HighValueProbability"]
customer_export=customers[export_cols].copy()
customer_export.insert(0, "data_source", source_label)
customer_export.insert(1, "methodology", methodology_label)
csv=customer_export.to_csv(index=False).encode('utf-8-sig')
st.download_button("Download customer value analysis (CSV)",csv,file_name="valuepilot_customer_value_analysis.csv",mime="text/csv")
seg_export=result['segment_summary'].copy()
seg_export.insert(0, "data_source", source_label); seg_export.insert(1, "methodology", methodology_label)
seg_csv=seg_export.to_csv(index=False).encode('utf-8-sig')
st.download_button("Download customer segmentation (CSV)",seg_csv,file_name="valuepilot_customer_segments.csv",mime="text/csv")
top_export=customers.nlargest(top_n, "Revenue")[export_cols].copy()
top_export.insert(0, "data_source", source_label); top_export.insert(1, "methodology", methodology_label)
st.download_button("Download top customers (CSV)",top_export.to_csv(index=False).encode('utf-8-sig'),file_name="valuepilot_top_customers.csv",mime="text/csv")
report_fields = result["model_metrics"] or {"predictive_classification_status": "Unavailable", "reason": result["quality"].get("predictive_classification_unavailable_reason", "Not available")}
report=pd.DataFrame([{"data_source":source_label,"methodology":methodology_label,**{k:v for k,v in report_fields.items() if not isinstance(v,(list,dict))}}])
st.download_button("Download model summary (CSV)",report.to_csv(index=False).encode('utf-8-sig'),file_name="valuepilot_model_summary.csv",mime="text/csv")
insights=[]
high_group=customers[customers["Segment"].astype(str)=="High-Value"]
if len(high_group):
    insights.append({"finding":"Historically high-value segment", "evidence":f"{len(high_group)} customers; mean feature-window revenue £{high_group['Revenue'].mean():.2f}", "action":"Test loyalty or early-access campaign", "kpi":"Repeat purchase rate and subsequent customer revenue", "limitation":"Historical revenue is not profit; campaign impact requires a holdout test."})
recency_group=high_group[high_group["RecencyCluster"]==0]
if len(recency_group):
    insights.append({"finding":"High-value customers in highest-recency cluster", "evidence":f"{len(recency_group)} customers", "action":"Test a re-engagement message with a holdout group", "kpi":"Reactivation rate and incremental revenue versus holdout", "limitation":"Recency is an observed signal, not proof of churn or causation."})
insight_export=pd.DataFrame(insights)
if not insight_export.empty:
    insight_export.insert(0,"data_source",source_label); insight_export.insert(1,"methodology",methodology_label)
st.download_button("Download marketing insights (CSV)",insight_export.to_csv(index=False).encode('utf-8-sig'),file_name="valuepilot_marketing_insights.csv",mime="text/csv",disabled=insight_export.empty)
st.caption("Exports include customer IDs because they are required to connect customer-level findings to CRM workflows. Review client privacy obligations before sharing exported files.")
