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
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

# Function to convert matplotlib figure to base64
def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches='tight')
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("ascii")
    plt.close(fig)
    return f"data:image/png;base64,{encoded}"

# Layout
app.layout = dbc.Container([
    html.H2("PPG Signal Monitoring Dashboard", className="text-center my-4"),

    # Upload
    dbc.Row(dbc.Col(
        dcc.Upload(
            id="upload-data",
            children=html.Div(["📂 Drag & Drop or ", html.A("Select CSV")]),
            style={
                "width": "100%", "height": "60px", "lineHeight": "60px",
                "borderWidth": "2px", "borderStyle": "dashed", "borderRadius": "10px",
                "textAlign": "center", "background": "#e6f7ff", "marginBottom": "10px"
            },
            multiple=False
        )
    ), className="my-2"),

    # Column + Sampling freq
    dbc.Row([
        dbc.Col(dcc.Dropdown(id="column-dropdown", options=[], placeholder="Select Column"), width=4),
        dbc.Col(dcc.Input(id="sampling-freq", type="number", placeholder="Sampling Freq (Hz)"), width=2)
    ], className="my-2", justify="center"),

    # Status message
    html.Div(id="status-msg", className="text-center mb-3"),

    # Hidden Stores
    dcc.Store(id="stored-data"),
    dcc.Store(id="processed-signal"),

    # Plots + Metrics
    dbc.Row([
        # Left: Plots
        dbc.Col([
            html.Div(id="left1-plot", className="mb-3"),
            html.Div(id="left2-plot", className="mb-3"),
            html.Div(id="left3-plot", className="mb-3"),
        ], width=3),

        # Right: Metrics in circles
        dbc.Col(html.Div(id="metrics-circles", style={"display":"flex","flexWrap":"wrap","justifyContent":"center"}), width=6)
    ])
], fluid=True)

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
        return None, [], f"❌ Error reading CSV: {e}"
    options = [{"label": col, "value": col} for col in df.columns]
    return df.to_json(date_format='iso', orient='split'), options, f"✅ Data uploaded: {filename}"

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
    sampling_freq = float(sampling_freq)
    if sampling_freq < 20:
        raise PreventUpdate
    df = pd.read_json(json_data, orient='split')
    raw_signal = df[selected_column].dropna().values
    n_samples = int(10 * sampling_freq)
    raw_epoch = raw_signal[:n_samples] if len(raw_signal)>=n_samples else raw_signal
    clean_signal = nk.ppg_clean(raw_epoch, sampling_rate=sampling_freq)
    info = nk.ppg_findpeaks(clean_signal, sampling_rate=sampling_freq)
    systolic_peaks = info["PPG_Peaks"]
    troughs, _ = find_peaks(-clean_signal)
    metrics = {}
    if len(systolic_peaks) > 1:
        rr_intervals = np.diff(systolic_peaks)/sampling_freq*1000
        hr = 60000/rr_intervals
        metrics["Avg Heart Rate (bpm)"] = np.mean(hr).round(2)
        metrics["Avg RR Interval (ms)"] = np.mean(rr_intervals).round(2)
    if len(troughs) > 1:
        trough_intervals = np.diff(troughs)/sampling_freq*1000
        metrics["Avg Trough Interval (ms)"] = np.mean(trough_intervals).round(2)
    return {
        "raw": raw_epoch.tolist(),
        "clean": clean_signal.tolist(),
        "systolic_peaks": systolic_peaks.tolist(),
        "troughs": troughs.tolist(),
        "metrics": metrics
    }

# Callback 3: Update Plots + Metrics
@app.callback(
    [Output("left1-plot", "children"),
     Output("left2-plot", "children"),
     Output("left3-plot", "children"),
     Output("metrics-circles", "children")],
    Input("processed-signal", "data"),
    State("sampling-freq", "value")
)
def update_plots(data, sampling_freq):
    if data is None or sampling_freq is None:
        raise PreventUpdate
    raw_epoch = np.array(data["raw"])
    clean_signal = np.array(data["clean"])
    systolic_peaks = np.array(data["systolic_peaks"])
    troughs = np.array(data["troughs"])
    metrics = data["metrics"]

    # Raw plot
    fig_raw, ax1 = plt.subplots(figsize=(4,1))
    ax1.plot(raw_epoch, color='blue'); ax1.set_title("Raw 10-sec Signal")
    left1_plot = html.Img(src=fig_to_base64(fig_raw), style={"width":"100%"})

    # Clean plot
    fig_clean, ax2 = plt.subplots(figsize=(4,1))
    ax2.plot(clean_signal, color='green'); ax2.set_title("Cleaned PPG")
    left2_plot = html.Img(src=fig_to_base64(fig_clean), style={"width":"100%"})

    # Peaks & troughs
    fig_peaks, ax3 = plt.subplots(figsize=(4,1))
    ax3.plot(clean_signal, color='black')
    ax3.plot(systolic_peaks, clean_signal[systolic_peaks], "ro", label="Systolic Peaks")
    ax3.plot(troughs, clean_signal[troughs], "go", label="Troughs")
    ax3.set_title("Peaks & Troughs")
    ax3.legend()
    left3_plot = html.Img(src=fig_to_base64(fig_peaks), style={"width":"100%"})

    # Metrics circles
    circle_style = {
        "width":"150px","height":"150px","borderRadius":"50%","background":"#ffeb99",
        "display":"flex","justifyContent":"center","alignItems":"center",
        "margin":"10px","flexDirection":"column","boxShadow":"2px 2px 10px #888",
        "transition":"transform 0.3s"
    }
    circles = []
    for k,v in metrics.items():
        circles.append(
            html.Div([
                html.H5(f"{v}", style={"margin":"0","fontWeight":"bold"}),
                html.P(k, style={"margin":"0","fontSize":"12px","textAlign":"center"})
            ], style=circle_style, className="hover-grow")
        )

    return left1_plot, left2_plot, left3_plot, circles

# Run app
if __name__ == "__main__":
    app.run(debug=True)
