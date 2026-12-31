"""Local demo for Invoice Anomaly Detection."""
import streamlit as st
from common import json_ready
from invoice_anomaly import run

st.set_page_config(page_title="Invoice Anomaly Detection",layout="wide")
st.title("Invoice Anomaly Detection")
st.caption("Synthetic data | Educational business case | Human review")
st.info("Flag unusual invoices for an accounts-payable review queue.")
use_llm=st.sidebar.checkbox("Use configured local Ollama model",disabled=not False)
if st.button("Run evaluation",type="primary"):
    try:
        with st.spinner("Running the demo"):
            result=json_ready(run(use_llm=use_llm))
        st.subheader("Evaluation")
        st.json(result["evaluation"])
        st.subheader("Decision support")
        st.write(result["decision"])
        with st.expander("Full example outputs"):
            st.json(result)
    except Exception as exc:
        st.error(str(exc))
