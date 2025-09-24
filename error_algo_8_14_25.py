import datetime
import math
import csv
import os

import time

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import scienceplots
plt.style.use(['science', "no-latex"])

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

import matplotlib.dates as mdates
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from tqdm import tqdm

measurement_to_plot_str = {
    'air_temp'  : 'Air Temperature',
    'wind_dir'  : 'Wind Direction',
    'rel_humid' : 'Relative Humidity',
    'sea_temp'  : 'Ground Temperature',
    'horiz_wind_speed'  : 'Horizontal Wind Speed',
    'air_press' :  'Air Pressure',
    'surface_temp' : 'Surface Temperature'
}

measurement_to_unit = {
    'air_temp'  : '°C',
    'wind_dir'  : 'Degrees',
    'rel_humid' : '%',
    'sea_temp'  : '°C',
    'horiz_wind_speed'  : 'ms',
    'air_press' :  'hPa',
    'surface_temp' : '°C'
}
measurement_to_unit_latex = {
    'air_temp'  : '°C',
    'wind_dir'  : 'Degrees',
    'rel_humid' : '%',
    'sea_temp'  : '°C',
    'horiz_wind_speed'  : 'ms',
    'air_press' :  'hPa',
    'surface_temp' : '°C'
}

class ErrorCalc():
    def __init__(self, window : int, climatology_window : int, center_date : datetime.datetime, 
                 data_file : str, node_list : list, metoc_csv_header_flag: bool, freq : str):
        """
        Initializes the ErrorCalc object

        window : The length of time for which the data will be averaged. i.e. if 1, the standard error will
            represent the standard error for one day
        
        climatology_window : The window for which data will be considered in the calculation. if 10, this object
            will look at 21 days worth of data when calculating standard error. (10 days before and 10 days after center date)

        center_date: The date for which error will be approximated

        data_file: Path to data file

        node_list: The list of nodes to be used

        metoc_csv_header_flag: Whether or not the data file has a header

        freq: The frequency of data points 
        """
        self.data_file = data_file
        self.data_file_dataframe = pd.read_csv(self.data_file)
        self.frequency = freq
        if metoc_csv_header_flag:
            self.data_file_dataframe['time'] = pd.to_datetime(self.data_file_dataframe['time_str_utc']).astype(int) // 10**9
            self.data_file_dataframe = self.data_file_dataframe.drop(columns=['time_str_utc'])

            rename_mapping = {
                'measurement_value': 'values',
                'measurement_name': 'measurement',
                'node': 'source'
            }
            self.data_file_dataframe = self.data_file_dataframe.rename(columns=rename_mapping)



        self.center_date = center_date
        if window % 2  == 0:
            raise KeyError('Window must be odd')
        self.window = window
        self.climatology_window = climatology_window
        self.node_list = node_list
        self.metoc_csv_header_flag = metoc_csv_header_flag

    def get_n_day_average(self, measurement):
        """
        Calculates the average value of a given measurement over a specified window (self.window) centered around 
        the current center date.

        Args:
            measurement (str): The specific measurement to filter the data by.

        Returns:
            float: The average value of the measurement over the specified window.
        """
        dr = pd.date_range(self.center_date - datetime.timedelta(hours=(self.window / 2) * 24),  
                           self.center_date + datetime.timedelta(hours=(self.window / 2) * 24), freq=self.frequency, tz='utc')
        return self.generate_n_day_dataframe(dr, measurement).mean(axis=None, skipna=True)

    def generate_n_day_dataframe(self, date_range_param, measurement):
        """
        Transforms the initial dataFrame into a dataFrame containing timeseries data for a specific measurement within a given date range.
        
        Args:
            date_range_param (list): List of datetime objects representing the date range.
            measurement (str): The specific measurement to filter the data by.

        Returns:
            pd.DataFrame: A DataFrame organized with timeseries data for the given measurement.
                        The DataFrame columns represent unique sources, and rows represent time points.
        """

        df = self.data_file_dataframe
        date_range = ([int(datetime.datetime.timestamp(i)) for i in date_range_param])
        # Remove entries we will not use
        df = df[(df['time'].isin(date_range))]
        df = df[((df['measurement'] == measurement))]
        if measurement == 'sea_temp':
            self.node_list = ["node_01",
                              "node_02",
                              "node_03",
                              "node_04",
                              "node_05"]
        df = df[(df['source'].isin(self.node_list))]
        df = df.groupby('time').head(len(self.node_list)).reset_index(drop=True)

        #Create an index to each unique row
        all_combinations = pd.MultiIndex.from_product([self.node_list, date_range], names=["source", "time"])
        # Set the index of the original DataFrame
        df.set_index(["source", "time"], inplace=True)

        df = df[~df.index.duplicated()] # The data has some strange duplicates, remove them

        # Reindex to include all combinations
        df = df.reindex(all_combinations).reset_index()

        organized_df = df.pivot(index='time', columns='source', values='values')

        return organized_df

    def generate_node_avg_dataframe(self, measurement):
        """
        Generate a DataFrame containing the average of the given measurement for each window within 
        self.climatology_window.
        
        Args:
            measurement (str): The specific measurement to filter the data by.

        Returns:
            pd.DataFrame: A DataFrame organized with the average of the given measurement for windows 
                          within self.climatology window. The Dataframe columns represent sources and 
                          the rows represent times
        """

        df = pd.DataFrame(columns=node_list)
        climatology_window_range = pd.date_range(
            self.center_date - datetime.timedelta(days=self.climatology_window), 
            self.center_date + datetime.timedelta(days=self.climatology_window),
            freq=f'{self.window}D',
            tz='utc')
        for i in climatology_window_range:
            dr = pd.date_range(
                i - datetime.timedelta(hours=(self.window / 2) * 24),  
                i + datetime.timedelta(hours=(self.window / 2) * 24),
                freq=self.frequency,
                tz='utc')
            row = self.generate_n_day_dataframe(dr, measurement).mean(axis=0, skipna=True).values
            if(len(row) != 0):
                df.loc[i] = row

        to_drop = []
        for i in df:
            if df[i].isnull().sum() >= df.shape[0] * .33:
                to_drop.append(i)

        df.drop(columns=to_drop, inplace=True)
        return df

    def generate_anom_df(self, df):
        """
        Generates an anomaly dataframe using the mean across axis 0 (columns)

        Args:
            df (pd.Dataframe): The dataframe for which to calculate anomalies.

        Returns:
            pd.DataFrame: Anomaly dataframe. Columns and rows identical to "df" columns and rows.
        """
        anom_df = pd.DataFrame.copy(df, True)
        anom_df -= df.mean(axis=0, skipna=True)
        return anom_df

    def calculate_sigma_s_sq(self, df):
        """
        Calculates sigma squared as described in Shen's paper

        Args:
            df (pd.DataFrame): The DataFrame containing the timeseries data.

        Returns:
            float: The calculated sigma squared value.
        """
        mean_anom_df = df.sub(df.mean(axis=1, skipna=True), axis=0)
        mean_anom_df_Sq = mean_anom_df ** 2
        return mean_anom_df_Sq.loc[pd.date_range(self.center_date - datetime.timedelta(days=self.window * 2), 
                                                 self.center_date + datetime.timedelta(days=self.window * 2),
                                                 freq=f'{self.window}D', tz='utc')].mean(axis=0, skipna=True).mean()

    def sample_mean(self, df, n, date):
        return df.loc[date].sample(n, replace=False).mean(skipna=True)

    def calculate_E_hat_sub_n(self, df, n, m):
        """
        Calculates E_n as described in Shen's paper

        Args:
            df (pd.DataFrame): The DataFrame containing the timeseries anomaly data.
            n (int): The sample size
            m (int): The number of samples to take

        Returns:
            float: The calculated E_n value.
        """
        date_range = pd.date_range(
            self.center_date - datetime.timedelta(days=self.window * 2), 
            self.center_date + datetime.timedelta(days=self.window * 2),
            freq=f'{self.window}D', tz='utc')
        results = []
        for date in date_range:
            sample_means_sub_pop_mean = []
            for _ in range(m):
                sample_means_sub_pop_mean.append(df.loc[date].mean(skipna=True) - self.sample_mean(df, n, date))
            sample_means_sub_pop_mean = np.array(sample_means_sub_pop_mean) ** 2
            results.append(np.nansum(sample_means_sub_pop_mean))
        return np.array(results).mean()

    def calculate_alpha(self, anomaly_dataframe, sig_sq):
        """
        Calculates the correlation coeffecient needed to calculate error variance as described in Shen's paper

        The correlation coefficient (alpha) is computed by taking the inverse of the sample size (n) and the 
        ratio of E_n to sigma squared, and then calculating the square of the Pearson correlation coefficient.

        Args:
            df (pd.DataFrame): The DataFrame containing the timeseries data.
            sig_sq (float): The sigma squared value.

        Returns:
            float: The calculated correlation coefficient (alpha).
        """
        x = []
        y = []
        num_samples = 1000
        for n in range(1, len(anomaly_dataframe.columns)):
            x.append(1 / n)
            y.append(self.calculate_E_hat_sub_n(anomaly_dataframe, n, num_samples) / sig_sq)
        alpha = np.corrcoef(x, y)[0][1] ** 2
        return alpha
    
    def chart_ci(self, date_range, measurement):
        """
        Charts the 95% confidence interval for the node data of the given measurement centered around each date 
        in the given date range.

        This function generates a plot that includes the mean measurement values and the 95% confidence interval 
        over the specified date range.

        Args:
            date_range (list): List of datetime objects representing the range of dates to chart.
            measurement (str): The specific measurement to filter the data by.

        Returns:
            None: The function generates a plotly figure and displays it.
        """
        og_center = self.center_date
        avgs = []
        ci_upper = []
        ci_lower = []
        for i in tqdm(date_range):
            self.center_date = i
            df = self.generate_node_avg_dataframe(measurement)
            anom_df = self.generate_anom_df(df)
            sig_sq = self.calculate_sigma_s_sq(anom_df)
            alpha = self.calculate_alpha(anom_df, sig_sq)
            avg = self.get_n_day_average(measurement)
            avgs.append(avg)
            if len(anom_df.columns) == 0:
                raise KeyError('Anomaly dataframe has zero columns')
            ci_upper.append(avg + math.sqrt(alpha * (sig_sq / len(anom_df.columns))) * 1.96)
            ci_lower.append(avg - math.sqrt(alpha * (sig_sq / len(anom_df.columns))) * 1.96)
            print('----------')
            print(i)
            print('sig_sq: ', sig_sq)
            print('alpha: ', alpha)
            print('N: ', len(anom_df.columns))
            print('SE: ', math.sqrt(alpha * (sig_sq / len(anom_df.columns))))
            print('AVG: ', C.get_n_day_average(measurement))
            print('----------')
        self.center_date = og_center
        fig = go.Figure([
        go.Scatter(
            x=date_range,
            y=avgs,
            line=dict(color='rgb(238, 50, 51)'),
            mode='lines',
            name='Node Average'
        ),
        go.Scatter(
            x=[i for i in date_range] + [i for i in date_range][::-1], # x, then x reversed
            y=ci_upper + ci_lower[::-1],
            fill='toself',
            fillcolor='rgba(238,50,51,0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            hoverinfo="skip",
            showlegend=False
        )
        ])
        fig.update_layout(
            xaxis_title='Date',
            yaxis_title=f'Mean {self.window} day air temperature',
            title=f'Air Temperature with Window = {self.window} and Width = {self.climatology_window}',
            hovermode='x',
            font=dict(size=20)
        )
        fig.update_layout(
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01,
            ))
        fig.show()

    def chart_measurements(self, date_range, measurement):
        df = self.generate_n_day_dataframe(date_range, measurement)
        nan_percentages = df.isna().mean() * 100
        for col, pct in nan_percentages.items():
            print(f"{col}: {pct:.2f}% NaN")
        fig = go.Figure()

        for col in df.columns:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(df.index, unit='s'),
                y=df[col],
                mode='lines',
                name=col
            ))

        fig.update_layout(
            title="Time Series of Nodes",
            xaxis_title="Time",
            yaxis_title="Value",
            hovermode="x unified"
        )

        fig.show()

    def chart_SE(self, date_range, measurement, sigma_flag=False, outliers=[]):
        """
        Charts the standard error for the node data of the given measurement centered around each date 
        in the given date range.

        This function generates a plot that includes the mean measurement values, the standard error, 
        and optionally the sigma squared values over the specified date range.

        Args:
            date_range (list): List of datetime objects representing the range of dates to chart.
            measurement (str): The specific measurement to filter the data by.
            sigma_flag (bool): If True, includes sigma squared values in the chart. Default is False.
            outliers   (list): List of filepaths to outliers csv's. If a nonempty list is entered for this
                                argument, the chart will have outlier dates overlayed.

        Returns:
            None: The function generates a plotly figure and displays it.
        """
        og_center = self.center_date
        avgs = []
        ci = []
        sig_list = []
        for i in tqdm(date_range):
            self.center_date = i
            df = self.generate_node_avg_dataframe(measurement)
            anom_df = self.generate_anom_df(df)
            sig_sq = self.calculate_sigma_s_sq(anom_df)
            sig_list.append(sig_sq)
            alpha = self.calculate_alpha(anom_df, sig_sq)
            avg = self.get_n_day_average(measurement)
            avgs.append(avg)
            print(sig_sq)
            if len(anom_df.columns) == 0:
                SE = None
            else:
                SE = (math.sqrt(alpha * (sig_sq / len(anom_df.columns))))
            ci.append(SE)
            print('----------')
            print('date: ', i)
            print('sig_sq: ', sig_sq)
            print('alpha: ', alpha)
            print('N: ', len(anom_df.columns))
            print('SE: ', SE)
            print('AVG: ', C.get_n_day_average(measurement))
            print('df: ', df)
            print('anom: ', anom_df)
            print('----------')
        self.center_date = og_center
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=date_range,
            y=avgs,
            marker=dict(color='rgb(0, 0, 0)'),
            name=f'Daily Mean {measurement_to_plot_str[measurement]}',
        ))

        fig.add_trace(go.Scatter(
            x=date_range,
            y=ci,
            name='<span style="color:rgb(214, 69, 65)">Standard Error</span>',
            yaxis='y2',
            marker=dict(color='rgb(214, 69, 65)'),
            fillcolor='rgb(214, 69, 65)'
        ))

        if sigma_flag: 
            fig.add_trace(go.Scatter(
                x=date_range,
                y=sig_list,
                name='<span style="color:rgb(20, 52, 164)">$\sigma^2$</span>',
                yaxis='y3',
                marker=dict(color='rgb(20, 52, 164)'),
                fillcolor='rgb(20, 52, 164)',
            ))

        avgs = np.array([x if x is not None else np.nan for x in avgs])
        ci = np.array([x if x is not None else np.nan for x in ci])

        fig.update_layout(
            xaxis_title='Date',
            yaxis=dict(
                title=f'Daily Mean {measurement_to_plot_str[measurement]} ({measurement_to_unit[measurement]})',
                showgrid=False,
                range=[np.nanmin(avgs) - .2 * np.nanmin(avgs), np.nanmax(avgs) + .4 * np.nanmax(avgs)],
                ),
            yaxis2=dict(
                title=f"Standard Error ({measurement_to_unit[measurement]})",
                side='right',
                anchor="x",
                overlaying="y",
                showgrid=False,
                color='rgb(214, 69, 65)',
                range=[np.nanmin(ci) - .2 * np.nanmin(ci), np.nanmax(ci) + .4 * np.nanmax(ci)],
                ),
            xaxis=dict(
                showgrid=False,
                ),
            title=f'{measurement_to_plot_str[measurement]} Error Assessment',
            hovermode='x',
            font=dict(size=25),
        )
        fig.update_layout(
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01,
            )
        )
        if sigma_flag:
            fig.update_layout(
                yaxis3=dict(
                    title=f"\$sigma^2 ({measurement_to_unit[measurement]}^2)$",
                    anchor="free",
                    overlaying="y",
                    showgrid=False,
                    color='rgb(20, 52, 164)',
                    side='right',
                    position=1,
                    range=[np.nanmin(sig_list) - .2 * np.nanmin(sig_list), np.nanmax(sig_list) + .4 * np.nanmax(sig_list)],
                    ),
                xaxis=dict(
                    domain=[0, .85],
                    ),
            )
        date_range = pd.date_range(center_date - datetime.timedelta(days=122), 
                                center_date + datetime.timedelta(days=122), freq=f'1D', tz='utc')
        
        if len(outliers) > 0:
            for file in outliers:
                out_dates = {}
                with open(file, 'r') as f:
                    reader = csv.reader(f)
                    next(reader)
                    for row in reader:
                        if row[1] == 'True':
                            if datetime.datetime.strptime(row[0][:10], '%Y-%m-%d') in out_dates:
                                out_dates[datetime.datetime.strptime(row[0][:10], '%Y-%m-%d')] += 1
                            else:
                                out_dates[datetime.datetime.strptime(row[0][:10], '%Y-%m-%d')] = 1
                outlier_dates = [i for i in out_dates if out_dates[i] > 70] #40 and 70
                outlier_dates = [datetime.datetime(i.year, i.month, i.day, 12) for i in outlier_dates]
                outlier_dates = [i for i in outlier_dates if i in date_range]
                for i in outlier_dates:
                    fig.add_vline(i, line_dash='dash', line_color='#0047AB', opacity=1)
                print(outlier_dates)
            fig.add_trace(go.Scatter(x=[outlier_dates[0]], 
                        y=[1], 
                        mode='lines', 
                        line=dict(color='#0047AB', width=2, dash='dash'),
                        opacity=1.0,
                        name='RANSAC Regression Outliers'))
        fig.show()

    def chart_SE_matplotlib(self, date_range, measurement, sigma_flag=False, outliers=[]):
        """
        Charts the standard error for the node data of the given measurement centered around each date 
        in the given date range.

        This function generates a plot that includes the mean measurement values, the standard error, 
        and optionally the sigma squared values over the specified date range.

        Args:
            date_range (list): List of datetime objects representing the range of dates to chart.
            measurement (str): The specific measurement to filter the data by.
            sigma_flag (bool): If True, includes sigma squared values in the chart. Default is False.
            outliers   (list): List of filepaths to outliers csv's. If a nonempty list is entered for this
                                argument, the chart will have outlier dates overlayed.

        Returns:
            None: The function generates a plotly figure and displays it.
        """
        og_center = self.center_date
        avgs = []
        ci = []
        sig_list = []
        alpha_list = []
        for i in tqdm(date_range):
            self.center_date = i
            df = self.generate_node_avg_dataframe(measurement)
            anom_df = self.generate_anom_df(df)
            sig_sq = self.calculate_sigma_s_sq(anom_df)
            sig_list.append(sig_sq)
            alpha = self.calculate_alpha(anom_df, sig_sq)
            avg = self.get_n_day_average(measurement)
            avgs.append(avg)
            if len(anom_df.columns) == 0:
                ci.append(None)
                print('Anomaly dataframe has zero columns')
                continue
            ci.append((math.sqrt(alpha * (sig_sq / len(anom_df.columns)))))
            alpha_list.append(alpha)
            print('----------')
            print('date: ', i)
            print('sig_sq: ', sig_sq)
            print('alpha: ', alpha)
            print('N: ', len(anom_df.columns))
            print('SE: ', math.sqrt(alpha * (sig_sq / len(anom_df.columns))))
            print('AVG: ', C.get_n_day_average(measurement))
            print('df: ', df)
            print('anom: ', anom_df)
            print('----------')
        sum = 0
        for i in alpha_list:
            sum += i
        print("ALPHA AVG: ", sum / len(alpha_list))
        self.center_date = og_center

        avgs = np.array([x if x is not None else np.nan for x in avgs])
        ci = np.array([x if x is not None else np.nan for x in ci])

        fig, ax1 = plt.subplots(figsize=(10, 7))

        y_bottom_buffer = .8
        y_top_buffer = .3

        ax1.plot(date_range, avgs, color='black', label=f'Daily Mean {measurement_to_plot_str[measurement]}',
                linestyle = '-')
        ax1.set_xlabel('Date', fontsize=16)
        ax1.set_ylabel(f'Daily Mean {measurement_to_plot_str[measurement]} ({measurement_to_unit_latex[measurement]})', fontsize=16)
        ax1.set_ylim([np.nanmin(avgs) - y_bottom_buffer * np.nanmin(avgs), np.nanmax(avgs) + y_top_buffer * np.nanmax(avgs)])
        ax1.grid(False)
        ax1.yaxis.label.set_fontname('arial')
        ax1.xaxis.label.set_fontname('arial')

        ax2 = ax1.twinx()
        ax2.plot(date_range, ci, color='blue', label='Standard Error', linestyle='-')
        ax2.set_ylabel(f'Standard Error ({measurement_to_unit_latex[measurement]})', color='blue', fontsize=16)
        ax2.set_ylim([np.nanmin(ci) - y_bottom_buffer * np.nanmin(ci), np.nanmax(ci) + y_top_buffer * np.nanmax(ci)])
        ax2.tick_params(axis='y', colors='blue')
        ax2.yaxis.label.set_color('blue')
        ax2.yaxis.label.set_fontname('arial')
        ax1.yaxis.label.set_fontname('arial')
        ax2.spines['right'].set_color('blue')


        if sigma_flag:
            ax3 = ax1.twinx()
            ax3.spines['right'].set_position(('outward', 60))
            ax3.plot(date_range, sig_list, color='black', label=r'$\sigma^2$')
            ax3.set_ylabel(r'$\sigma^2$ ({measurement_to_unit_latex[measurement]}^2)', color='black', fontsize=16)
            ax3.set_ylim([np.nanmin(sig_list) - y_bottom_buffer * np.nanmin(sig_list), np.nanmax(sig_list) + y_top_buffer    * np.nanmax(sig_list)])

        plt.title(f'Daily mean {measurement_to_plot_str[measurement].lower()} and standard error', fontsize=18)
        ax1.tick_params(axis='both', which='major', labelsize=14)
        plt.yticks(fontsize=14)

        fp = FontProperties(family="arial", size=12)
        for lbl in ax1.get_xticklabels() + ax1.get_yticklabels() + ax2.get_xticklabels() + ax2.get_yticklabels():
            lbl.set_fontproperties(fp)

        # draw short, red vertical markers (10%–90% of axes height)
        ymin_frac, ymax_frac = .01, .05

        if len(outliers) > 0:
            outlier_labeled = False
            for file in outliers:
                out_dates = {}
                with open(file, 'r') as f:
                    reader = csv.reader(f)
                    next(reader)
                    for row in reader:
                        if row[1] == 'True':
                            date = pd.to_datetime(row[0][:10])
                            out_dates[date] = out_dates.get(date, 0) + 1

                outlier_dates = [d for d, cnt in out_dates.items() if cnt > 40]

                for outlier_date in outlier_dates:
                    if not outlier_labeled:
                        ax1.axvline(outlier_date, ymin=ymin_frac, ymax=ymax_frac,
                                    color='red', linestyle='-', linewidth=1,
                                    label='Time Markers for Outliers', zorder=1)
                        outlier_labeled = True
                    else:
                        ax1.axvline(outlier_date, ymin=ymin_frac, ymax=ymax_frac,
                                    color='red', linestyle='-', linewidth=1, zorder=1)


        # collect all handles/labels from every axes (incl. twinx)
        handles, labels = [], []
        for ax in fig.axes:
            h, l = ax.get_legend_handles_labels()
            handles += h; labels += l

        # swap the 2nd and 3rd entries (0-based: 1 ↔ 2)
        if len(outliers) > 0:
            i, j = 1, 2
            handles[i], handles[j] = handles[j], handles[i]
            labels[i],  labels[j]  = labels[j],  labels[i]

            legend = fig.legend(handles, labels,
                                loc='upper left', bbox_to_anchor=(0.13, 0.87),
                                framealpha=1, fontsize=14, labelcolor='linecolor')
        else:
            legend = fig.legend(loc='upper left', bbox_to_anchor=(0.13, 0.87),
                                framealpha=1, fontsize=14, labelcolor='linecolor')


        frame = legend.get_frame()
        frame.set_facecolor('white')
        frame.set_edgecolor('black')
        frame.set_linewidth(2)
        legend.set_zorder(100)
        legend.set_frame_on(True)
        if len(outliers) > 0:
            plt.title(f'Daily mean {measurement_to_plot_str[measurement].lower()} and standard error \nwith marks for observation outliers', fontsize=18)


        os.makedirs("ims", exist_ok=True)
        plt.savefig(f'ims/{measurement}.eps', format='eps')
        plt.show()
        print()

if __name__ == '__main__':

    w = 1
    b = 15
    days = 120
    # node_list = ["node_01",
    #              "node_02",
    #              "node_03",
    #              "node_04",
    #              "node_05"]
    node_list = ["node_01_01",
                 "node_01_02",
                 "node_02_01",
                 "node_03_01",
                 "node_04_01",
                 "node_05_01",
                 "node_05_02"]
    measurement = 'rel_humid'
    center_date = datetime.datetime(2024, 2, 15, 12)
    date_range = pd.date_range(center_date - datetime.timedelta(days=days), 
                                center_date + datetime.timedelta(days=days), freq=f'1D', tz='utc')
    
    C = ErrorCalc(window=w, climatology_window=b, center_date=center_date, 
                node_list=node_list, data_file='/Users/shanestevenson/NREIP/ORFAD/params/sensor_data_big.csv',
                metoc_csv_header_flag=False, freq='15min')
    # C.chart_SE_matplotlib(date_range, measurement, outliers=[])
    C.chart_SE_matplotlib(date_range, measurement, outliers=['/Users/shanestevenson/NREIP/ORFAD/params/outliers_air_temp_xnode_01_01_ynode_01_02.csv',
                                                             '/Users/shanestevenson/NREIP/ORFAD/params/outliers_air_temp_xnode_01_01_ynode_02_01.csv',
                                                             '/Users/shanestevenson/NREIP/ORFAD/params/outliers_air_temp_xnode_01_01_ynode_03_01.csv',
                                                             '/Users/shanestevenson/NREIP/ORFAD/params/outliers_air_temp_xnode_01_01_ynode_05_01.csv',
                                                             '/Users/shanestevenson/NREIP/ORFAD/params/outliers_air_temp_xnode_01_02_ynode_05_02 1.csv',
                                                             '/Users/shanestevenson/NREIP/ORFAD/params/outliers_air_temp_xnode_05_01_ynode_05_02.csv'])
    
    # C.chart_SE_matplotlib(date_range, measurement, outliers=['/Users/shanestevenson/NREIP/ORFAD/params/outliers_rel_humid_xnode_01_01_ynode_05_01 1.csv',
    #                                                          '/Users/shanestevenson/NREIP/ORFAD/params/outliers_rel_humid_xnode_01_02_ynode_05_02 1.csv',])