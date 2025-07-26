import os
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import torch
import argparse


def get_loss_curves_for_fixed_and_learnables_delays(
    ndde_fixed_saved_model_path, ndde_saved_model_path
):
    loss_dic_fixed = dict()
    loss_dic_learnable = dict()

    for sub_dir in os.listdir(ndde_fixed_saved_model_path):
        path = os.path.join(ndde_fixed_saved_model_path, sub_dir)
        data = torch.load(
            os.path.join(path, "dde/saved_data/last_training_loss.pt"),
            weights_only=True,
        )
        delay_init = torch.load(
            os.path.join(path, "dde/saved_data/last_delay_values.pt"), weights_only=True
        )[0]
        loss_dic_fixed[delay_init] = data

    for sub_dir in os.listdir(ndde_saved_model_path):
        path = os.path.join(ndde_saved_model_path, sub_dir)
        data = torch.load(
            os.path.join(path, "dde/saved_data/last_training_loss.pt"),
            weights_only=True,
        )
        delay_init = torch.load(
            os.path.join(path, "dde/saved_data/last_delay_values.pt"), weights_only=True
        )[0]
        loss_dic_learnable[delay_init] = data

    return loss_dic_fixed, loss_dic_learnable


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--ndde_saved_model_path", type=str)
    parser.add_argument("--ndde_fixed_saved_model_path", type=str)
    args = parser.parse_args()

    device = "cpu"
    ndde_saved_model_path = args.ndde_saved_model_path
    ndde_fixed_saved_model_path = args.ndde_fixed_saved_model_path

    # ########################################################
    # ### PLOTTING LOSS MSE FOR FIXED AND LEARNABLE DELAYS ###
    # ########################################################

    # loss_dic_fixed, loss_dic_learnable = (
    #     get_loss_curves_for_fixed_and_learnables_delays(
    #         ndde_fixed_saved_model_path, ndde_saved_model_path
    #     )
    # )

    # all_unique_delay_floats = set()
    # for data_dict in [loss_dic_fixed, loss_dic_learnable]:
    #     for delay_init in data_dict.keys():
    #         all_unique_delay_floats.add(round(delay_init.item(), 4))

    # sorted_unique_delays = sorted(list(all_unique_delay_floats))

    # colors_palette = [mcolors.to_hex(c) for c in plt.get_cmap("tab10").colors]
    # delay_to_color_map = {
    #     delay_val: colors_palette[i % len(colors_palette)]
    #     for i, delay_val in enumerate(sorted_unique_delays)
    # }

    # font = {"size": 25}
    # plt.rc("font", **font)
    # fig = plt.figure(figsize=(20, 20))
    # ax = fig.add_subplot(111, projection="3d")

    # plot_configs = [
    #     (loss_dic_fixed, None, "Fixed"),
    #     (loss_dic_learnable, "--", "Learnt"),
    # ]

    # for data_dict, line_style, type_label in plot_configs:
    #     for delay_init, train_loss in data_dict.items():

    #         delay_init = round(delay_init.item(), 4)
    #         plot_color = delay_to_color_map.get(delay_init)

    #         train_loss = np.array(train_loss)
    #         processed_loss = np.where(train_loss > 2.0, 1.0, train_loss)

    #         smoothing_window = 100
    #         smoothed_loss = processed_loss
    #         current_smoothing_window = max(1, smoothing_window)

    #         if (
    #             current_smoothing_window > 1
    #             and len(processed_loss) >= current_smoothing_window
    #         ):
    #             kernel = np.ones(current_smoothing_window) / current_smoothing_window
    #             smoothed_loss = np.convolve(processed_loss, kernel, mode="valid")

    #         smoothed_loss = smoothed_loss[100:]
    #         # Plotting: X=delay, Y=steps, Z=loss
    #         ax.plot(
    #             np.full_like(smoothed_loss, delay_init),
    #             np.arange(len(smoothed_loss)),
    #             smoothed_loss,
    #             color=plot_color,
    #             linestyle=line_style,
    #             linewidth=5.0,
    #         )

    # # 4. Update the legend
    # dotted_line_proxy = plt.Line2D(
    #     [0], [0], linestyle="--", color="gray", linewidth=2.0
    # )
    # solid_line_proxy = plt.Line2D([0], [0], linestyle="-", color="gray", linewidth=2.0)

    # linestyle_legend = ax.legend(
    #     [solid_line_proxy, dotted_line_proxy],
    #     [r"Fixed $\tau$", r"Learnt $\tau$"],
    #     loc="upper left",
    #     fontsize=14,
    # )
    # ax.add_artist(linestyle_legend)

    # # Axes configuration
    # ax.set_zscale("log")
    # ax.set_xlabel(r"Delay initialization $\tau$", labelpad=25, fontsize=20)
    # ax.set_ylabel("Steps", labelpad=25, fontsize=20)
    # ax.set_zlabel("Loss", labelpad=25, fontsize=20)
    # # ax.tick_params(axis='both', which='major', labelsize=20)
    # ax.view_init(elev=30, azim=45)
    # ax.invert_yaxis()
    # plt.tight_layout(rect=[0, 0, 0.9, 0.95])
    # plt.show()


    ########################################################
    ### PLOTTING LOSS MSE FOR FIXED AND LEARNABLE DELAYS ###
    ########################################################

    
    loss_dic_fixed, loss_dic_learnable = (
        get_loss_curves_for_fixed_and_learnables_delays(
            ndde_fixed_saved_model_path, ndde_saved_model_path
        )
    )

    all_unique_delay_floats = set()
    for data_dict in [loss_dic_fixed, loss_dic_learnable]:
        for delay_init_val in data_dict.keys(): # delay_init_val is already a float
            all_unique_delay_floats.add(round(delay_init_val.item(), 4)) # CORRECTED: Removed .item()

    sorted_unique_delays = sorted(list(all_unique_delay_floats))

    # Using a Plotly-friendly color sequence or Matplotlib's and converting
    # Plotly has its own nice default color cycles too.
    # For consistency with your original, let's use tab10.
    # Ensure these imports are present at the top of your script:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors # Make sure this is imported
    import plotly.graph_objects as go
    import numpy as np # Make sure numpy is imported for np.array etc.

    colors_palette_mpl = plt.get_cmap("tab10").colors
    colors_palette_hex = [mcolors.to_hex(c) for c in colors_palette_mpl]

    delay_to_color_map = {
        delay_val: colors_palette_hex[i % len(colors_palette_hex)]
        for i, delay_val in enumerate(sorted_unique_delays)
    }

    # fig = go.Figure() # Initialize Plotly Figure

    # plot_configs = [
    #     (loss_dic_fixed, "solid", "Fixed τ", "Fixed"), # Plotly uses 'solid', 'dash', 'dot', etc.
    #     (loss_dic_learnable, "dash", "Learnt τ", "Learnt"),
    # ]

    # for data_dict, line_style_str, type_label_html, type_label_group in plot_configs:
    #     for delay_init_val, train_loss_tensor in data_dict.items(): # delay_init_val is a float
    #         # delay_init_val is already the float key from the dictionary
    #         delay_init_val_rounded = round(delay_init_val.item(), 4) # CORRECTED: Removed .item()
    #         plot_color = delay_to_color_map.get(delay_init_val_rounded)

    #         # Ensure train_loss_tensor is actually a tensor or list that can be converted
    #         if not isinstance(train_loss_tensor, (torch.Tensor, list, np.ndarray)):
    #             print(f"Warning: Unexpected type for train_loss_tensor: {type(train_loss_tensor)}. Skipping.")
    #             continue
            
    #         train_loss = np.array(train_loss_tensor) # Convert tensor/list to numpy array
    #         processed_loss = np.where(train_loss > 2.0, 1.0, train_loss)

    #         smoothing_window = 100
    #         smoothed_loss = processed_loss # Initialize with original
    #         current_smoothing_window = max(1, smoothing_window)

    #         if (
    #             current_smoothing_window > 1
    #             and len(processed_loss) >= current_smoothing_window
    #         ):
    #             kernel = np.ones(current_smoothing_window) / current_smoothing_window
    #             smoothed_loss = np.convolve(processed_loss, kernel, mode="valid")

    #         # Make sure to apply slicing *after* potential convolution
    #         if len(smoothed_loss) > 100 : #Check if enough elements for slicing
    #             smoothed_loss = smoothed_loss[100:]
    #         else: # If not enough elements after smoothing (or no smoothing), decide how to handle
    #               # For example, use all available smoothed points or skip if too few
    #             if len(smoothed_loss) == 0:
    #                 print(f"Warning: Smoothed loss for delay {delay_init_val_rounded} resulted in 0 points after initial processing. Skipping trace.")
    #                 continue
    #             # If you still want to plot even if less than 100 points remaining AFTER smoothing
    #             # print(f"Info: Smoothed loss for delay {delay_init_val_rounded} has {len(smoothed_loss)} points (less than 100 for slicing). Plotting all.")


    #         if len(smoothed_loss) == 0: # Skip if no data after processing and slicing
    #             print(f"Warning: Smoothed loss for delay {delay_init_val_rounded} resulted in 0 points after slicing. Skipping trace.")
    #             continue

    #         steps = np.arange(len(smoothed_loss))

    #         # Name for the trace in legend (combines delay and type)
    #         # Use HTML for rich text in legend like tau
    #         trace_name = f"{type_label_html}, init: {delay_init_val_rounded:.2f}"

    #         # Add trace to Plotly figure
    #         fig.add_trace(
    #             go.Scatter3d(
    #                 x=np.full_like(smoothed_loss, delay_init_val_rounded),
    #                 y=steps,
    #                 z=smoothed_loss,
    #                 mode='lines',
    #                 line=dict(color=plot_color, width=4, dash=line_style_str), # Plotly line style
    #                 name=trace_name,
    #                 legendgroup=type_label_group, # Group traces for toggling
    #                 hovertemplate= (
    #                     f"<b>Delay (τ)</b>: {delay_init_val_rounded:.2f}<br>"
    #                     f"<b>Type</b>: {type_label_group}<br>"
    #                     "<b>Step</b>: %{y}<br>"
    #                     "<b>Loss</b>: %{z:.4f}<extra></extra>" # <extra></extra> removes trace info
    #                 )
    #             )
    #         )

    # # Axes configuration
    # fig.update_layout(
    #     title_text="Loss Curves for Fixed and Learnable Delays", # Use title_text
    #     scene=dict(
    #         xaxis_title_text=r"Delay initialization τ", # MathJax rendering for τ. Use _text suffix
    #         yaxis_title_text="Steps",
    #         zaxis_title_text="Loss",
    #         zaxis_type="log", # Log scale for Z
    #         yaxis_autorange="reversed", # Invert Y-axis
    #         camera=dict(
    #             eye=dict(x=1.5, y=1.5, z=0.75) # Adjust for a good initial view (similar to elev, azim)
    #         )
    #     ),
    #     legend_title_text="Trace Legend",
    #     font=dict(size=15), # General font size
    #     margin=dict(l=0, r=0, b=0, t=50) # Adjust margins, t=50 for title
    # )
    # fig.write_html("loss_curves_fixed_vs_learnable_delays.html") # Save as HTML
    # fig.show()


    fig = go.Figure()
    traces_added_count = 0

    # --- Define labels for the style legend ---
    style_legend_labels = {
        "Fixed": r"Fixed τ",  # Using r"..." for LaTeX if Plotly renderer supports it
        "Learnt": r"Learnt τ"
    }

    plot_configs = [
        # (data_dict, plotly_linestyle, html_label_for_trace, group_name_for_legend_toggling)
        (loss_dic_fixed, "solid", "Fixed τ", "Fixed"),
        (loss_dic_learnable, "dash", "Learnt τ", "Learnt"),
    ]

    for data_dict, line_style_str, type_label_html, type_label_group in plot_configs:
      
        
        # Add dummy trace for style legend ONCE per group (if not already added)
        # We use a flag to ensure it's added only once for "Fixed" and once for "Learnt"
        # Alternatively, add them after the main loop.
        
        for delay_init_val, train_loss_tensor in data_dict.items():
            # ... (your existing data processing logic for each trace)
            delay_init_val_rounded = round(delay_init_val.item(), 4)
            plot_color = delay_to_color_map.get(delay_init_val_rounded, 'grey') # Default to grey if not found

            train_loss_np = np.array(train_loss_tensor, dtype=float)
            if len(train_loss_np) == 0:
                continue

            processed_loss = np.where(train_loss_np > 2.0, 2.0, train_loss_np) 
            processed_loss = np.where(processed_loss <= 0, 1e-9, processed_loss) 

            smoothing_window = 100
            smoothed_loss_conv = processed_loss 
            current_smoothing_window = max(1, smoothing_window)

            if (current_smoothing_window > 1 and len(processed_loss) >= current_smoothing_window):
                kernel = np.ones(current_smoothing_window) / current_smoothing_window
                smoothed_loss_conv = np.convolve(processed_loss, kernel, mode="valid")
            
            slice_start_index = 100 
            final_loss_to_plot = np.array([]) 

            if len(smoothed_loss_conv) > slice_start_index:
                final_loss_to_plot = smoothed_loss_conv[slice_start_index:]


            if len(final_loss_to_plot) == 0:
                continue

            steps = np.arange(len(final_loss_to_plot))
            x_coords = np.full_like(final_loss_to_plot, delay_init_val_rounded)
            
            # Main trace name (includes delay value)
            # The color will be handled by delay_to_color_map
            trace_name = f"{type_label_html}, Delay: {delay_init_val_rounded:.2f}"
            
            fig.add_trace(
                go.Scatter3d(
                    x=x_coords,
                    y=steps,
                    z=final_loss_to_plot,
                    mode='lines',
                    line=dict(color=plot_color, width=10, dash=line_style_str),
                    name=trace_name,
                    legendgroup=type_label_group, # Group by "Fixed" or "Learnt"
                    showlegend=False, # Ensure individual traces show in legend by default
                    hovertemplate= (
                        f"<b>Delay (τ)</b>: {delay_init_val_rounded:.2f}<br>"
                        f"<b>Type</b>: {type_label_group}<br>"
                        "<b>Step</b>: %{y}<br>"
                        "<b>Loss</b>: %{z:.4f}<extra></extra>"
                    )
                )
            )
            traces_added_count += 1


    # --- Add dummy traces for the line style legend ---
    # These traces won't contain actual data visible on the plot.
    # We plot a single point at None or far away to make them invisible.
    # They are only for the legend entries.
    if traces_added_count > 0: # Only add style legend if there's data
        print("\n--- Adding dummy traces for style legend ---")
        # Fixed Style
        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], # Invisible point
            mode='lines',
            line=dict(color='black', width=4, dash='solid'),
            name=style_legend_labels["Fixed"],
            legendgroup="style_legend", # A separate group for these legend items
            showlegend=True
        ))
        print(f"  Added style legend entry: {style_legend_labels['Fixed']}")

        # Learnt Style
        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], # Invisible point
            mode='lines',
            line=dict(color='black', width=4, dash='dash'),
            name=style_legend_labels["Learnt"],
            legendgroup="style_legend",
            showlegend=True
        ))
        print(f"  Added style legend entry: {style_legend_labels['Learnt']}")


     # --- UPDATED LAYOUT SECTION ---
    axis_title_font_size = 22  # New variable for axis titles
    axis_tick_font_size = 15   # New variable for axis tick labels

    fig.update_layout(
        title_text="Loss Curves for Fixed and Learnable Delays",
        title_font_size=24, # Font size for the main plot title
        scene=dict(
            xaxis=dict(
                title=dict(
                    text="Delay initialization τ",
                    font=dict(size=axis_title_font_size),  # Corrected: font for title
                ),
                tickfont=dict(size=axis_tick_font_size)   # Font for tick labels
            ),
            yaxis=dict(
                title=dict(
                    text="Steps",
                    font=dict(size=axis_title_font_size),  # Corrected: font for title
                ),
                tickfont=dict(size=axis_tick_font_size),  # Font for tick labels
                autorange="reversed"                      # Keep this setting
            ),
            zaxis=dict(
                title=dict(
                    text="Loss",
                    font=dict(size=axis_title_font_size),  # Corrected: font for title
                ),
                tickfont=dict(size=axis_tick_font_size),  # Font for tick labels
                type="log"                                # Keep log scale
            ),
            camera=dict(eye=dict(x=1.8, y=-1.8, z=0.8)), # Keep camera settings
        ),
        legend_title_text="Legend", # General title for the whole legend box
        legend=dict(
        x=0.25,
        y=0.75,
        xanchor='left',
        yanchor='top',
        bgcolor='rgba(255, 255, 255, 0.7)',
        bordercolor='rgba(0, 0, 0, 0.5)',
        borderwidth=1,
        # title_text="Line Styles", # You can add this if you like
        font=dict(size=20)
        ),
        font=dict(size=12),
        margin=dict(l=10, r=10, b=10, t=60, pad=20) #might need to be increased if legend is outside
    )


    html_output_file = "3d_loss_plot_with_style_legend.html"
    fig.write_html(html_output_file)
