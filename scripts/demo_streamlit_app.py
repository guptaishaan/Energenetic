#!/usr/bin/env python3
"""Streamlit demo app for MDM VEE Agent."""

import sys
from pathlib import Path

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

from mdm_agent.io.loader import load_intervals, load_exceptions
from mdm_agent.evaluation.metrics import calculate_metrics


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="MDM VEE Agent Demo",
        page_icon="⚡",
        layout="wide"
    )
    
    st.title("⚡ MDM VEE Exception Auto-Resolver Demo")
    st.markdown("---")
    
    # Sidebar for file selection
    st.sidebar.header("Data Files")
    
    # File paths
    data_file = st.sidebar.text_input(
        "Data with Exceptions", 
        value="data/interim/with_exceptions.parquet"
    )
    exceptions_file = st.sidebar.text_input(
        "Detected Exceptions", 
        value="data/interim/detected_exceptions.jsonl"
    )
    proposals_file = st.sidebar.text_input(
        "Fix Proposals", 
        value="data/interim/proposals.jsonl"
    )
    fixed_file = st.sidebar.text_input(
        "Fixed Data", 
        value="data/processed/fixed.parquet"
    )
    truth_file = st.sidebar.text_input(
        "Ground Truth", 
        value="data/raw/clean.parquet"
    )
    
    # Load data
    try:
        data_df = load_intervals(data_file)
        st.sidebar.success("✅ Data loaded successfully")
    except Exception as e:
        st.sidebar.error(f"❌ Error loading data: {e}")
        return
    
    # Load exceptions
    try:
        exceptions = load_exceptions(exceptions_file)
        st.sidebar.success(f"✅ Loaded {len(exceptions)} exceptions")
    except Exception as e:
        st.sidebar.error(f"❌ Error loading exceptions: {e}")
        exceptions = []
    
    # Load proposals
    try:
        proposals = load_exceptions(proposals_file)
        st.sidebar.success(f"✅ Loaded {len(proposals)} proposals")
    except Exception as e:
        st.sidebar.error(f"❌ Error loading proposals: {e}")
        proposals = []
    
    # Load fixed data
    try:
        fixed_df = load_intervals(fixed_file)
        st.sidebar.success("✅ Fixed data loaded")
    except Exception as e:
        st.sidebar.error(f"❌ Error loading fixed data: {e}")
        fixed_df = None
    
    # Load truth data
    try:
        truth_df = load_intervals(truth_file)
        st.sidebar.success("✅ Truth data loaded")
    except Exception as e:
        st.sidebar.error(f"❌ Error loading truth data: {e}")
        truth_df = None
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["📊 Exceptions", "🔧 Proposals", "📈 Results"])
    
    with tab1:
        show_exceptions_tab(data_df, exceptions)
    
    with tab2:
        show_proposals_tab(data_df, proposals)
    
    with tab3:
        show_results_tab(data_df, fixed_df, truth_df, exceptions, proposals)


def show_exceptions_tab(data_df, exceptions):
    """Show exceptions tab."""
    st.header("📊 Detected Exceptions")
    
    if not exceptions:
        st.warning("No exceptions loaded. Please check the file path in the sidebar.")
        return
    
    # Convert exceptions to DataFrame for display
    exceptions_df = pd.DataFrame(exceptions)
    
    # Add exception type counts
    if 'etype' in exceptions_df.columns:
        st.subheader("Exception Types")
        type_counts = exceptions_df['etype'].value_counts()
        fig, ax = plt.subplots(figsize=(8, 4))
        type_counts.plot(kind='bar', ax=ax)
        ax.set_title("Exception Types Distribution")
        ax.set_ylabel("Count")
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
    
    # Show exceptions table
    st.subheader("Exception Details")
    if 'start_ts' in exceptions_df.columns and 'end_ts' in exceptions_df.columns:
        # Convert timestamps to datetime for display
        exceptions_df['start_ts'] = pd.to_datetime(exceptions_df['start_ts'])
        exceptions_df['end_ts'] = pd.to_datetime(exceptions_df['end_ts'])
        
        # Select columns to display
        display_cols = ['meter_id', 'etype', 'start_ts', 'end_ts']
        if 'details' in exceptions_df.columns:
            display_cols.append('details')
        
        st.dataframe(exceptions_df[display_cols], use_container_width=True)
    
    # Exception preview
    st.subheader("Exception Preview")
    if exceptions:
        selected_exception = st.selectbox(
            "Select an exception to preview:",
            options=range(len(exceptions)),
            format_func=lambda x: f"{exceptions[x].get('meter_id', 'Unknown')} - {exceptions[x].get('etype', 'Unknown')} - {exceptions[x].get('start_ts', 'Unknown')}"
        )
        
        if selected_exception is not None:
            exception = exceptions[selected_exception]
            meter_id = exception.get('meter_id')
            start_ts = pd.to_datetime(exception.get('start_ts'))
            end_ts = pd.to_datetime(exception.get('end_ts'))
            
            # Get meter data around the exception
            meter_data = data_df[data_df['meter_id'] == meter_id].copy()
            meter_data['timestamp'] = pd.to_datetime(meter_data['timestamp'])
            
            # Show data around the exception time
            window_start = start_ts - pd.Timedelta(hours=2)
            window_end = end_ts + pd.Timedelta(hours=2)
            
            window_data = meter_data[
                (meter_data['timestamp'] >= window_start) & 
                (meter_data['timestamp'] <= window_end)
            ]
            
            if len(window_data) > 0:
                fig, ax = plt.subplots(figsize=(12, 6))
                ax.plot(window_data['timestamp'], window_data['kwh'], 'b-', linewidth=1, alpha=0.7)
                
                # Highlight the exception period
                exception_data = window_data[
                    (window_data['timestamp'] >= start_ts) & 
                    (window_data['timestamp'] <= end_ts)
                ]
                if len(exception_data) > 0:
                    ax.scatter(exception_data['timestamp'], exception_data['kwh'], 
                             color='red', s=50, alpha=0.8, label='Exception')
                
                ax.set_title(f"Usage Pattern - {meter_id}")
                ax.set_ylabel("kWh")
                ax.grid(True, alpha=0.3)
                ax.legend()
                plt.xticks(rotation=45)
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.warning("No data found for the selected exception period.")


def show_proposals_tab(data_df, proposals):
    """Show proposals tab."""
    st.header("🔧 Fix Proposals")
    
    if not proposals:
        st.warning("No proposals loaded. Please check the file path in the sidebar.")
        return
    
    # Convert proposals to DataFrame for display
    proposals_df = pd.DataFrame(proposals)
    
    # Show confidence distribution
    if 'confidence' in proposals_df.columns:
        st.subheader("Proposal Confidence Distribution")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(proposals_df['confidence'], bins=20, alpha=0.7, edgecolor='black')
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Count")
        ax.set_title("Distribution of Proposal Confidence Scores")
        plt.tight_layout()
        st.pyplot(fig)
    
    # Show proposals table
    st.subheader("Proposal Details")
    if 'method' in proposals_df.columns:
        method_counts = proposals_df['method'].value_counts()
        st.write("**Methods Used:**")
        for method, count in method_counts.items():
            st.write(f"- {method}: {count}")
    
    # Display proposals
    display_cols = ['meter_id', 'method', 'confidence', 'reason']
    if 'timestamps' in proposals_df.columns:
        display_cols.append('timestamps')
    
    st.dataframe(proposals_df[display_cols], use_container_width=True)
    
    # Proposal preview
    st.subheader("Proposal Preview")
    if proposals:
        selected_proposal = st.selectbox(
            "Select a proposal to preview:",
            options=range(len(proposals)),
            format_func=lambda x: f"{proposals[x].get('meter_id', 'Unknown')} - {proposals[x].get('method', 'Unknown')} - Confidence: {proposals[x].get('confidence', 0):.2f}"
        )
        
        if selected_proposal is not None:
            proposal = proposals[selected_proposal]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Before Values:**")
                if 'before_values' in proposal:
                    st.write(proposal['before_values'])
            
            with col2:
                st.write("**After Values:**")
                if 'after_values' in proposal:
                    st.write(proposal['after_values'])
            
            st.write("**Reason:**")
            st.write(proposal.get('reason', 'No reason provided'))


def show_results_tab(data_df, fixed_df, truth_df, exceptions, proposals):
    """Show results tab."""
    st.header("📈 Results & Performance")
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", len(data_df))
    
    with col2:
        st.metric("Exceptions Detected", len(exceptions))
    
    with col3:
        if proposals:
            avg_confidence = np.mean([p.get('confidence', 0) for p in proposals])
            st.metric("Avg Confidence", f"{avg_confidence:.2f}")
        else:
            st.metric("Avg Confidence", "N/A")
    
    with col4:
        if fixed_df is not None:
            st.metric("Fixed Records", len(fixed_df))
        else:
            st.metric("Fixed Records", "N/A")
    
    # Evaluation metrics
    if fixed_df is not None and truth_df is not None:
        st.subheader("Evaluation Metrics")
        
        try:
            metrics = calculate_metrics(fixed_df, truth_df)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("MAE", f"{metrics['mae']:.4f}")
            
            with col2:
                st.metric("MAPE", f"{metrics['mape']:.2f}%")
            
            with col3:
                st.metric("RMSE", f"{metrics['rmse']:.4f}")
            
            # Show detailed metrics
            st.write("**Detailed Metrics:**")
            for key, value in metrics.items():
                if isinstance(value, float):
                    st.write(f"- {key}: {value:.4f}")
                else:
                    st.write(f"- {key}: {value}")
        
        except Exception as e:
            st.error(f"Error calculating metrics: {e}")
    
    # Method distribution
    if proposals:
        st.subheader("Fix Methods Distribution")
        proposals_df = pd.DataFrame(proposals)
        if 'method' in proposals_df.columns:
            method_counts = proposals_df['method'].value_counts()
            fig, ax = plt.subplots(figsize=(10, 6))
            method_counts.plot(kind='bar', ax=ax)
            ax.set_title("Distribution of Fix Methods")
            ax.set_ylabel("Count")
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
    
    # Before/After comparison
    if fixed_df is not None and len(data_df) > 0:
        st.subheader("Before vs After Comparison")
        
        # Select a meter for comparison
        meters = data_df['meter_id'].unique()
        selected_meter = st.selectbox("Select meter for comparison:", meters)
        
        if selected_meter:
            # Get data for the selected meter
            original_data = data_df[data_df['meter_id'] == selected_meter].copy()
            fixed_data = fixed_df[fixed_df['meter_id'] == selected_meter].copy()
            
            # Convert timestamps
            original_data['timestamp'] = pd.to_datetime(original_data['timestamp'])
            fixed_data['timestamp'] = pd.to_datetime(fixed_data['timestamp'])
            
            # Plot comparison
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            # Original data
            ax1.plot(original_data['timestamp'], original_data['kwh'], 'r-', linewidth=1, alpha=0.7, label='Original')
            ax1.set_title(f"Original Data - {selected_meter}")
            ax1.set_ylabel("kWh")
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # Fixed data
            ax2.plot(fixed_data['timestamp'], fixed_data['kwh'], 'g-', linewidth=1, alpha=0.7, label='Fixed')
            ax2.set_title(f"Fixed Data - {selected_meter}")
            ax2.set_ylabel("kWh")
            ax2.set_xlabel("Timestamp")
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            
            plt.tight_layout()
            st.pyplot(fig)


if __name__ == "__main__":
    main() 