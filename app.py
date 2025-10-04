# Import libraries
import dash
from dash import html, dcc, Output, Input, State
import dash_bootstrap_components as dbc
import pandas as pd
import io
import base64
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
from scipy.signal import find_peaks
from dash.exceptions import PreventUpdate

# Initialize Dash
# Add a custom CSS block for the hover effect and better circle centering/spacing
custom_css = """
.hover-grow:hover {
    transform: scale(1.05);
    cursor: default;
}
.metric-container {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-around; /* Use space-around for better spacing */
    align-content: flex-start; /* Align content to the top */
    height: 100%; /* Ensure it takes full column height */
    padding: 10px;
}
.plot-card {
    border: 1px solid #dee2e6;
    border-radius: 0.25rem;
    padding: 10px;
    margin-bottom: 15px;
    box-shadow: 0 0.125rem 0.25rem rgba(0, 0, 0, 0.075);
    background-color: white;
}
"""

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.index_string = f'''
<!DOCTYPE html>
<html>
    <head>
        {{%metas%}}
        <title>{{%title%}}</title>
        {{%favicon%}}
        {{%css%}}
        <style>{custom_css}</style>
    </head>
    <body>
        {{%app_entry%}}
        <footer>
            {{%config%}}
            {{%scripts%}}
            {{%renderer%}}
        </footer>
    </body>
</html>
'''

# Function to convert matplotlib figure to base64
def fig_to_base64(fig):
    buf = io.BytesIO()
    # Increased DPI for better image quality
    fig.savefig(buf, format="png", bbox_inches='tight', dpi=150)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("ascii")
    plt.close(fig)
    return f"data:image/png;base64,{encoded}"

# Layout
app.layout = dbc.Container([
    html.H2("PPG Signal Monitoring Dashboard", className="text-center my-4 text-primary"),

    # Upload Row
    dbc.Row(dbc.Col(
        dcc.Upload(
            id="upload-data",
            children=html.Div(["📂 Drag & Drop or ", html.A("Select CSV File")]),
            style={
                "width": "100%", "height": "60px", "lineHeight": "60px",
                "borderWidth": "2px", "borderStyle": "dashed", "borderRadius": "10px",
                "textAlign": "center", "background": "#f0f8ff", "marginBottom": "10px",
                "borderColor": "#007bff"
            },
            multiple=False
        )
    ), className="my-3"),

    # Column + Sampling freq Row
    dbc.Row([
        dbc.Col(
            dcc.Dropdown(
                id="column-dropdown", 
                options=[], 
                placeholder="1. Select PPG Column (e.g. 'PPG')", 
                style={"backgroundColor": "#e9ecef"}
            ), 
            width=6
        ),
        dbc.Col(
            dcc.Input(
                id="sampling-freq", 
                type="number", 
                placeholder="2. Sampling Freq (Hz)",
                min=20,
                style={"width": "100%"}
            ), 
            width=3
        ),
        dbc.Col(
            html.Div(id="status-msg", className="text-center text-muted"), # Status message moved here for visibility
            width=3
        )
    ], className="my-3", justify="center"),

    # Horizontal Line Separator
    html.Hr(),

    # Hidden Stores
    dcc.Store(id="stored-data"),
    dcc.Store(id="processed-signal"),

    # Plots (Left) + Metrics (Right) Row - **Perfect Position and Shape**
    dbc.Row([
        # Left: Plots Column (width=6)
        dbc.Col([
            html.H4("Visualizations (First 10s)", className="text-center text-secondary mb-3"),
            html.Div(id="left1-plot", className="plot-card"),
            html.Div(id="left2-plot", className="plot-card"),
            html.Div(id="left3-plot", className="plot-card"),
        ], width=6, className="p-3"),

        # Right: Metrics Column (width=6)
        dbc.Col([
            html.H4("Calculated Metrics", className="text-center text-secondary mb-3"),
            # Container for metrics circles with custom class
            html.Div(
                id="metrics-circles", 
                className="metric-container" 
            )
        ], width=6, className="p-3 border-start border-light bg-light rounded-3")
    ], className="my-4")
], fluid=True, style={"maxWidth": "1400px"}) # Constrain max width for better appearance

# Callback 1: Store CSV
@app.callback(
    [Output("stored-data", "data"),
     Output("column-dropdown", "options"),
     Output("status-msg", "children")],
    Input("upload-data", "contents"),
    State("upload-data", "filename")
)
def store_csv(contents, filename):
    if contents is None:
        raise PreventUpdate
    try:
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        df = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
    except Exception as e:
        return None, [], html.Span(f"❌ Error reading CSV: {e}", className="text-danger")
    
    options = [{"label": col, "value": col} for col in df.columns]
    return df.to_json(date_format='iso', orient='split'), options, html.Span(f"✅ Data uploaded: {filename}", className="text-success")

# Callback 2: Process Signal
@app.callback(
    Output("processed-signal", "data"),
    [Input("column-dropdown", "value"),
     Input("sampling-freq", "value")],
    State("stored-data", "data")
)
def process_signal(selected_column, sampling_freq, json_data):
    if json_data is None or selected_column is None or sampling_freq is None:
        raise PreventUpdate
    try:
        sampling_freq = float(sampling_freq)
    except ValueError:
        raise PreventUpdate # Handle case where input is not a valid number
    
    if sampling_freq < 20:
        # A realistic minimum for PPG processing
        raise PreventUpdate
    
    df = pd.read_json(json_data, orient='split')
    
    # Check if the column exists and has numeric data
    if selected_column not in df.columns or not pd.api.types.is_numeric_dtype(df[selected_column]):
        # Prevent update if column is missing or not numeric (this scenario is partially mitigated by the dropdown only showing existing columns, but good for robustness)
        raise PreventUpdate

    raw_signal = df[selected_column].dropna().values
    
    # Use max 15 seconds for processing a sample epoch
    n_samples = int(15 * sampling_freq) 
    raw_epoch = raw_signal[:n_samples] if len(raw_signal)>=n_samples else raw_signal
    
    if len(raw_epoch) < int(2 * sampling_freq): # Need at least 2 seconds of data
         raise PreventUpdate

    # PPG Processing using NeuroKit2
    clean_signal = nk.ppg_clean(raw_epoch, sampling_rate=sampling_freq)
    
    # Find systolic peaks
    # Using 'nk.ppg_findpeaks' for reliable systolic peak detection
    info = nk.ppg_findpeaks(clean_signal, sampling_rate=sampling_freq)
    systolic_peaks = info["PPG_Peaks"]
    
    # Find diastolic troughs (simplified: local minima)
    troughs_indices, _ = find_peaks(-clean_signal, distance=int(sampling_freq/4)) # Require some distance between troughs
    
    metrics = {}
    
    if len(systolic_peaks) > 1:
        # Calculate RR intervals in seconds first, then convert to ms
        rr_intervals_s = np.diff(systolic_peaks) / sampling_freq
        rr_intervals_ms = rr_intervals_s * 1000
        
        # Heart Rate (BPM)
        hr = 60 / rr_intervals_s
        metrics["Avg Heart Rate (bpm)"] = np.mean(hr).round(1)
        metrics["Avg RR Interval (ms)"] = np.mean(rr_intervals_ms).round(1)
        
        # HRV Metric: RMSSD (Root Mean Square of Successive Differences)
        rmssd = np.sqrt(np.mean(np.diff(rr_intervals_ms)**2))
        metrics["RMSSD (ms)"] = rmssd.round(1)

    return {
        "raw": raw_epoch.tolist(),
        "clean": clean_signal.tolist(),
        "systolic_peaks": systolic_peaks.tolist(),
        "troughs": troughs_indices.tolist(),
        "metrics": metrics
    }

# Callback 3: Update Plots + Metrics
@app.callback(
    [Output("left1-plot", "children"),
     Output("left2-plot", "children"),
     Output("left3-plot", "children"),
     Output("metrics-circles", "children")],
    Input("processed-signal", "data"),
    State("sampling-freq", "value") # Pass sampling freq to use in plot titles if needed
)
def update_plots(data, sampling_freq):
    if data is None:
        raise PreventUpdate
        
    # Default message if no data or processing failed
    no_data_msg = html.Div([
        html.P("Waiting for valid data to be processed...", className="text-center text-warning p-4")
    ])

    if not data or not data.get("raw"):
        return no_data_msg, no_data_msg, no_data_msg, []

    # Unpack data
    raw_epoch = np.array(data["raw"])
    clean_signal = np.array(data["clean"])
    systolic_peaks = np.array(data["systolic_peaks"], dtype=int)
    troughs = np.array(data["troughs"], dtype=int)
    metrics = data["metrics"]
    
    # Determine the time vector for more informative plots
    n_samples = len(raw_epoch)
    sampling_freq = float(sampling_freq) if sampling_freq else 50 # Default if state is somehow missed
    time_vector = np.arange(n_samples) / sampling_freq
    
    plot_width_inches = 7 # Increased width for better look in the column
    plot_height_inches = 2.5 # Reduced height slightly

    # --- Plot 1: Raw Signal ---
    fig_raw, ax1 = plt.subplots(figsize=(plot_width_inches, plot_height_inches))
    ax1.plot(time_vector, raw_epoch, color='#4682b4', linewidth=1.5)
    ax1.set_title("Raw PPG Signal", fontsize=12)
    ax1.set_xlabel("Time (s)", fontsize=10)
    ax1.set_ylabel("Amplitude", fontsize=10)
    ax1.tick_params(axis='both', which='major', labelsize=8)
    fig_raw.tight_layout()
    left1_plot = html.Img(src=fig_to_base64(fig_raw), style={"width": "100%", "height": "auto"})

    # --- Plot 2: Cleaned Signal ---
    fig_clean, ax2 = plt.subplots(figsize=(plot_width_inches, plot_height_inches))
    ax2.plot(time_vector, clean_signal, color='#2e8b57', linewidth=1.5)
    ax2.set_title("Cleaned PPG Signal (Filtered)", fontsize=12)
    ax2.set_xlabel("Time (s)", fontsize=10)
    ax2.set_ylabel("Amplitude", fontsize=10)
    ax2.tick_params(axis='both', which='major', labelsize=8)
    fig_clean.tight_layout()
    left2_plot = html.Img(src=fig_to_base64(fig_clean), style={"width": "100%", "height": "auto"})

    # --- Plot 3: Peaks & Troughs ---
    fig_peaks, ax3 = plt.subplots(figsize=(plot_width_inches, plot_height_inches))
    ax3.plot(time_vector, clean_signal, color='black', alpha=0.7)
    
    # Ensure peaks are within bounds before plotting
    valid_peaks = systolic_peaks[systolic_peaks < len(clean_signal)]
    valid_troughs = troughs[troughs < len(clean_signal)]
    
    if len(valid_peaks) > 0:
        ax3.plot(time_vector[valid_peaks], clean_signal[valid_peaks], "ro", markersize=5, label="Systolic Peaks")
    if len(valid_troughs) > 0:
        ax3.plot(time_vector[valid_troughs], clean_signal[valid_troughs], "bo", markersize=5, label="Diastolic Troughs")
        
    ax3.set_title("Detected Peaks & Troughs", fontsize=12)
    ax3.set_xlabel("Time (s)", fontsize=10)
    ax3.set_ylabel("Amplitude", fontsize=10)
    ax3.legend(loc='upper right', fontsize=8)
    ax3.tick_params(axis='both', which='major', labelsize=8)
    fig_peaks.tight_layout()
    left3_plot = html.Img(src=fig_to_base64(fig_peaks), style={"width": "100%", "height": "auto"})

    # --- Metrics Circles ---
    circle_style = {
        "width": "140px", "height": "140px", "borderRadius": "50%", 
        "background": "#d4edda", # Light green/blue for a pleasant metric look
        "color": "#155724",     # Dark green text
        "border": "3px solid #c3e6cb",
        "display": "flex", "justifyContent": "center", "alignItems": "center",
        "margin": "10px", "flexDirection": "column", 
        "boxShadow": "0 4px 8px rgba(0, 0, 0, 0.1)",
        "transition": "transform 0.3s, box-shadow 0.3s",
        "userSelect": "none" # Prevent text selection
    }
    
    # Define color mappings for different types of metrics
    metric_colors = {
        "Avg Heart Rate (bpm)": {"bg": "#ffeeba", "text": "#856404", "border": "#fff3cd"}, # Yellow
        "Avg RR Interval (ms)": {"bg": "#bee5eb", "text": "#0c5460", "border": "#d1ecf1"}, # Cyan
        "RMSSD (ms)": {"bg": "#f8d7da", "text": "#721c24", "border": "#f5c6cb"}, # Red (for a key HRV metric)
        "Avg Trough Interval (ms)": {"bg": "#d6d8d9", "text": "#383d41", "border": "#e2e3e5"}, # Gray
    }
    
    circles = []
    # Sort keys for consistent display order
    sorted_metrics = sorted(metrics.items(), key=lambda item: list(metric_colors.keys()).index(item[0]) if item[0] in metric_colors else 99)

    for k, v in sorted_metrics:
        style = circle_style.copy()
        colors = metric_colors.get(k, {"bg": "#d4edda", "text": "#155724", "border": "#c3e6cb"})
        style.update({
            "background": colors["bg"],
            "color": colors["text"],
            "border": f"3px solid {colors['border']}"
        })

        circles.append(
            html.Div([
                html.H4(f"{v}", style={"margin": "0", "fontWeight": "900", "fontSize": "24px"}),
                html.P(k, style={"margin": "0", "fontSize": "11px", "textAlign": "center", "padding": "0 5px"})
            ], style=style, className="hover-grow")
        )

    return left1_plot, left2_plot, left3_plot, circles

# Run app
if __name__ == "__main__":
    app.run(debug=True)
