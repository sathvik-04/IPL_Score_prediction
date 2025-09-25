import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objs as go
import numpy as np
import joblib
import torch
import json

# Page configuration
st.set_page_config(
    page_title="IPL Analytics & Prediction Dashboard",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------
# Data Loading Functions
# ---------------------------
@st.cache_data
# def load_analysis_data():
#     try:
#         deliveries_data = pd.read_excel('C:/D drive files/2008-2023/analysis_ball_by_ball_2008_2023.xlsx')
#         match_data = pd.read_excel('analysis_ipl_match_result_2008_2023.xlsx')
#         return deliveries_data, match_data
#     except:
#         st.error("Could not load analysis data files. Please ensure 'analysis_ball_by_ball_2008_2023.xlsx' and 'analysis_ipl_match_result_2008_2023.xlsx' are in the directory.")
#         return None, None

@st.cache_data
def load_analysis_data():
    """Load cricket analysis data with robust path handling"""
    import os
    
    # Check environment variable first
    env_path = os.getenv('sklearn_env')
    
    search_paths = []
    if env_path:
        search_paths.append(env_path)
        search_paths.append(os.path.join(env_path, '2008-2023'))
    
    # Add your specific path and fallbacks
    search_paths.extend([
        r'C:\D drive files\2008-2023',  # Your exact path
        './data/raw/',
        './',
        './2008-2023/'
    ])
    
    required_files = {
        'ball_by_ball': 'analysis_ball_by_ball_2008_2023.xlsx',
        'match_results': 'analysis_ipl_match_result_2008_2023.xlsx'
    }
    
    found_files = {}
    
    # Search for files
    for path in search_paths:
        if os.path.exists(path):
            for file_type, filename in required_files.items():
                full_path = os.path.join(path, filename)
                if os.path.exists(full_path) and file_type not in found_files:
                    found_files[file_type] = full_path
                    
    if len(found_files) != len(required_files):
        st.error("Could not find required data files!")
        st.info("Searched in these locations:")
        for path in search_paths:
            exists = "✅" if os.path.exists(path) else "❌"
            st.write(f"   {exists} {path}")
        return None, None
    
    try:
        deliveries_data = pd.read_excel(found_files['ball_by_ball'])
        match_data = pd.read_excel(found_files['match_results'])
        #st.success("✅ Data loaded successfully!")
        return deliveries_data, match_data
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None

@st.cache_resource
def load_score_prediction_model():
    try:
        filename = 'C:/D drive files/2008-2023/forest_model.pkl'
        regressor = joblib.load(filename)
        return regressor
    except Exception as e:
        st.error(f"Could not load score prediction model: {str(e)}")
        st.info("Please ensure 'C:/D drive files/2008-2023/forest_model.pkl' exists")
        return None

@st.cache_resource
def load_powerplay_model():
    try:
        with open('C:/D drive files/2008-2023/label_encode.json') as f:
            encode_data = json.load(f)
        
        class linearRegression(torch.nn.Module):
            def __init__(self, inputSize, outputSize):
                super(linearRegression, self).__init__()
                self.linear = torch.nn.Linear(inputSize, outputSize)

            def forward(self, x):
                out = self.linear(x)
                return out

        loaded_model = linearRegression(20, 1)
        loaded_model.load_state_dict(torch.load('C:/D drive files/2008-2023/v2_test15_model copy.pt')['model_state_dict'])
        loaded_model.eval()
        return loaded_model, encode_data
    except Exception as e:
        st.error(f"Could not load powerplay prediction model: {str(e)}")
        st.info("Files should be at: 'Powerplay Score/dataset/label_encode.json' and 'Powerplay Score/model/v2_test15_model.pt'")
        return None, None

@st.cache_resource
def load_winner_prediction_model():
    try:
        model = joblib.load('C:/D drive files/2008-2023/model.pkl')
        historic_data = pd.read_excel('C:/D drive files/2008-2023/matches.xlsx')
        return model, historic_data
    except:
        st.error("Could not load winner prediction model files from 'Winner prediction/' folder")
        return None, None

# ---------------------------
# Data Analysis Functions
# ---------------------------
@st.cache_data
def preprocess_analysis_data(deliveries_data, match_data):
    season_data = match_data[['id', 'Season']].merge(deliveries_data, left_on='id', right_on='id', how='left').drop('id', axis=1)
    season = season_data.groupby(['Season'])['total_runs'].sum().reset_index()
    match_data['Season'] = pd.DatetimeIndex(match_data['Date']).year
    match_per_season = match_data.groupby(['Season'])['id'].count().reset_index().rename(columns={'id': 'matches'})
    runs_per_season = pd.concat([match_per_season, season.iloc[:, 1]], axis=1)
    runs_per_season['Runs scored per match'] = runs_per_season['total_runs'] / runs_per_season['matches']
    runs_per_season.set_index('Season', inplace=True)
    return match_per_season, season, runs_per_season

@st.cache_data
def generate_plots(match_per_season, season, runs_per_season):
    colors = ['turquoise'] * 16
    colors[5] = 'crimson'
    fig_matches = px.bar(match_per_season, x='Season', y='matches', labels=dict(x="Season", y="Count"))
    fig_matches.update_layout(title="Number of matches played in different seasons", title_font_size=26, template='simple_white')
    fig_matches.update_traces(marker_line_color='black', marker_line_width=2.5, opacity=1, marker_color=colors)
    fig_runs = px.line(season, x='Season', y='total_runs')
    fig_runs.update_layout(title="Total Runs Across the Seasons", title_font_size=26, template='simple_white')
    fig_runs_per_match = px.line(runs_per_season, x=runs_per_season.index, y="Runs scored per match")
    fig_runs_per_match.update_layout(title="Runs scored per match across seasons", title_font_size=26, template='simple_white')
    return fig_matches, fig_runs, fig_runs_per_match

@st.cache_data
def generate_toss_plots(match_data):
    colors = ['turquoise'] * 18
    colors[0] = 'crimson'
    toss = match_data['TossWinner'].value_counts()
    fig_toss_win = px.bar(y=toss, x=toss.index, labels=dict(x="Team", y="Count"))
    fig_toss_win.update_layout(title="No. of tosses won by each team", title_font_size=26, template='simple_white')
    fig_toss_win.update_traces(marker_line_color='black', marker_line_width=2.5, opacity=1, marker_color=colors)
    temp_series = match_data.TossDecision.value_counts()
    labels = temp_series.index
    values = (temp_series / temp_series.sum()) * 100
    fig_toss_decision = go.Figure(data=[go.Pie(labels=labels, values=values, hole=.3)])
    fig_toss_decision.update_traces(hoverinfo='label+percent', textinfo='label+percent', textfont_size=20,
                                    marker=dict(colors=colors, line=dict(color='#000000', width=3)))
    fig_toss_decision.update_layout(title="Toss decision percentage", title_font_size=30)
    
    # Additional toss analysis
    fig_toss_decision_across_season = px.histogram(match_data, x='Season', color='TossDecision',
                                                   color_discrete_sequence=colors, barmode='group')
    fig_toss_decision_across_season.update_layout(title="Toss decision in different seasons", title_font_size=26,
                                                  template='simple_white')
    fig_toss_decision_across_season.update_traces(marker_line_color='black', marker_line_width=2.5, opacity=1)
    
    # Toss win vs match win correlation
    match_data['toss_win_game_win'] = np.where(match_data['TossWinner'] == match_data['WinningTeam'], 'Yes', 'No')
    labels = ["Yes", "No"]
    values = match_data['toss_win_game_win'].value_counts()
    fig_toss_win_implication = go.Figure(data=[go.Pie(labels=labels, values=values, hole=.3)])
    fig_toss_win_implication.update_traces(hoverinfo='label+percent', textinfo='label+percent', textfont_size=20,
                                           marker=dict(colors=colors, line=dict(color='#000000', width=3)))
    fig_toss_win_implication.update_layout(title="Winning toss implies winning matches?", title_font_size=30)
    
    return fig_toss_win, fig_toss_decision, fig_toss_decision_across_season, fig_toss_win_implication

@st.cache_data
def generate_team_performance_plots(match_data):
    matches_played_byteams = pd.concat([match_data['Team1'], match_data['Team2']], axis=1)
    teams = (matches_played_byteams['Team1'].value_counts() + matches_played_byteams['Team2'].value_counts()).reset_index()
    teams.columns = ['Team Name', 'Total Matches played']
    wins = pd.DataFrame(match_data['WinningTeam'].value_counts()).reset_index()
    wins.columns = ['Team Name', 'Wins']
    played = teams.merge(wins, left_on='Team Name', right_on='Team Name', how='inner')
    played['% Win'] = (played['Wins'] / played['Total Matches played']) * 100
    colors = ['turquoise'] * 18
    colors[9] = 'crimson'
    fig_total_matches = px.bar(x=played['Team Name'], y=played['Total Matches played'], labels=dict(x="Team Name", y="Count"))
    fig_total_matches.update_layout(title="Total number of matches played", title_font_size=26, template='simple_white')
    fig_total_matches.update_traces(marker_line_color='black', marker_line_width=2.5, opacity=1, marker_color=colors)
    fig_most_wins = px.bar(x=played['Team Name'], y=played['Wins'], labels=dict(x="Team Name", y="Count"))
    fig_most_wins.update_layout(title="Total Win by teams", title_font_size=26, template='simple_white')
    fig_most_wins.update_traces(marker_line_color='black', marker_line_width=2.5, opacity=1, marker_color=colors)
    colors[5] = 'crimson'
    fig_win_percentage = px.bar(x=played['Team Name'], y=played['% Win'], labels=dict(x="Team Name", y="Count"))
    fig_win_percentage.update_layout(title="Win % by teams", title_font_size=26, template='simple_white')
    fig_win_percentage.update_traces(marker_line_color='black', marker_line_width=2.5, opacity=1, marker_color=colors)
    return fig_total_matches, fig_most_wins, fig_win_percentage

@st.cache_data
def generate_venue_analysis(match_data):
    venue_stats = match_data.groupby('Venue').agg({
        'id': 'count',
        'WinningTeam': lambda x: x.mode()[0] if not x.empty else 'Unknown'
    }).reset_index()
    venue_stats.columns = ['Venue', 'Matches_Played', 'Most_Successful_Team']
    venue_stats = venue_stats.sort_values('Matches_Played', ascending=False).head(10)
    
    fig_venue = px.bar(venue_stats, x='Matches_Played', y='Venue', orientation='h',
                       labels=dict(x="Matches Played", y="Venue"))
    fig_venue.update_layout(title="Top 10 Most Used Venues", title_font_size=26, template='simple_white')
    fig_venue.update_traces(marker_color='lightcoral')
    return fig_venue, venue_stats

@st.cache_data
def generate_innings_comparison(deliveries_data):
    inning1_data = deliveries_data[deliveries_data['inning'] == 1]
    inning2_data = deliveries_data[deliveries_data['inning'] == 2]
    
    fig_inning1 = px.box(inning1_data, y='total_runs', x='batting_team', color='batting_team')
    fig_inning1.update_layout(title="First Innings - Score Distribution by Team", title_font_size=20, template='simple_white')
    
    fig_inning2 = px.box(inning2_data, y='total_runs', x='batting_team', color='batting_team')
    fig_inning2.update_layout(title="Second Innings - Score Distribution by Team", title_font_size=20, template='simple_white')
    
    return fig_inning1, fig_inning2

@st.cache_data
def most_balls_faced(deliveries_data):
    balls_played = deliveries_data.groupby('batsman')['ball'].count().reset_index()
    balls_played.columns = ['Batsman', 'Balls_Faced']
    balls_played.sort_values(by='Balls_Faced', ascending=False, inplace=True)
    return balls_played.head(10)

@st.cache_data
def most_4s(deliveries_data):
    four = deliveries_data[deliveries_data['batsman_runs'] == 4]
    runs_4 = four.groupby('batsman')['batsman_runs'].count().reset_index()
    runs_4.columns = ['Batsman', '4s']
    runs_4.sort_values(by='4s', ascending=False, inplace=True)
    return runs_4.head(10)

@st.cache_data
def most_6s(deliveries_data):
    six = deliveries_data[deliveries_data['batsman_runs'] == 6]
    runs_6 = six.groupby('batsman')['batsman_runs'].count().reset_index()
    runs_6.columns = ['Batsman', '6s']
    runs_6.sort_values(by='6s', ascending=False, inplace=True)
    return runs_6.head(10)

@st.cache_data
def highest_strike_rate(deliveries_data):
    runs = deliveries_data.groupby('batsman')['batsman_runs'].sum().reset_index()
    runs.columns = ['Batsman', 'runs']
    balls_played = deliveries_data.groupby('batsman')['ball'].count().reset_index()
    balls_played.columns = ['Batsman', 'ball']
    runs_4 = most_4s(deliveries_data)
    runs_6 = most_6s(deliveries_data)
    player = pd.concat([runs.set_index('Batsman'), balls_played.set_index('Batsman'), 
                       runs_4.set_index('Batsman'), runs_6.set_index('Batsman')], axis=1).fillna(0)
    player['strike_rate'] = player['runs'] / player['ball'] * 100
    sr = player[player['ball'] > 100].sort_values(by='strike_rate', ascending=False)
    return sr[['strike_rate']].head(10)

@st.cache_data
def team_comparison_data(match_data, team1, team2):
    compare = match_data[((match_data['Team1'] == team1) | (match_data['Team2'] == team1)) &
                         ((match_data['Team1'] == team2) | (match_data['Team2'] == team2))]
    colors = ['turquoise', 'crimson']
    fig = px.histogram(compare, x='Season', color='WinningTeam', barmode='group', color_discrete_sequence=colors)
    fig.update_layout(title=f"Team Comparison: {team1} vs {team2}", title_font_size=26, template='simple_white')
    fig.update_traces(marker_line_color='black', marker_line_width=2.5, opacity=1)
    return fig

@st.cache_data
def top_run_scorers(deliveries_data):
    runs = deliveries_data.groupby('batsman')['batsman_runs'].sum().reset_index()
    runs.columns = ['Batsman', 'runs']
    runs.sort_values(by='runs', ascending=False, inplace=True)
    return runs.head(10)

@st.cache_data
def leading_wicket_takers(deliveries_data):
    dismissal_kinds = ['caught', 'bowled', 'lbw', 'caught and bowled', 'stumped', 'hit wicket']
    hwt = deliveries_data[deliveries_data['dismissal_kind'].isin(dismissal_kinds)]
    bowlers = hwt['bowler'].value_counts().reset_index()
    bowlers.columns = ['Bowler', 'Wickets']
    bowlers.sort_values(by='Wickets', ascending=False, inplace=True)
    return bowlers.head(10)

# ---------------------------
# Player Battle Analysis Functions  
# ---------------------------
@st.cache_data
def analyze_batsman_vs_bowler(deliveries_data, batsman, bowler):
    # Filter data for specific batsman vs bowler matchups
    head_to_head = deliveries_data[
        (deliveries_data['batsman'] == batsman) & 
        (deliveries_data['bowler'] == bowler)
    ]
    
    if len(head_to_head) == 0:
        return None
    
    # Calculate statistics
    total_runs = head_to_head['batsman_runs'].sum()
    balls_faced = len(head_to_head)
    dismissals = len(head_to_head[head_to_head['dismissal_kind'].notna()])
    fours = len(head_to_head[head_to_head['batsman_runs'] == 4])
    sixes = len(head_to_head[head_to_head['batsman_runs'] == 6])
    strike_rate = (total_runs / balls_faced * 100) if balls_faced > 0 else 0
    
    return {
        'total_runs': total_runs,
        'balls_faced': balls_faced,
        'dismissals': dismissals,
        'fours': fours,
        'sixes': sixes,
        'strike_rate': round(strike_rate, 2),
        'average': round(total_runs / dismissals, 2) if dismissals > 0 else 'Not Out'
    }

@st.cache_data
def get_player_venue_stats(deliveries_data, match_data, player, venue, is_batsman=True):
    # Get matches at the venue
    venue_matches = match_data[match_data['Venue'] == venue]['id'].tolist()
    venue_deliveries = deliveries_data[deliveries_data['id'].isin(venue_matches)]
    
    if is_batsman:
        player_data = venue_deliveries[venue_deliveries['batsman'] == player]
        if len(player_data) == 0:
            return None
        
        total_runs = player_data['batsman_runs'].sum()
        balls_faced = len(player_data)
        dismissals = len(player_data[player_data['dismissal_kind'].notna()])
        fours = len(player_data[player_data['batsman_runs'] == 4])
        sixes = len(player_data[player_data['batsman_runs'] == 6])
        
        return {
            'total_runs': total_runs,
            'balls_faced': balls_faced,
            'dismissals': dismissals,
            'fours': fours,
            'sixes': sixes,
            'matches': len(player_data['id'].unique()),
            'strike_rate': round(total_runs / balls_faced * 100, 2) if balls_faced > 0 else 0
        }
    else:
        player_data = venue_deliveries[venue_deliveries['bowler'] == player]
        if len(player_data) == 0:
            return None
        
        balls_bowled = len(player_data)
        runs_conceded = player_data['total_runs'].sum()
        wickets = len(player_data[player_data['dismissal_kind'].notna() & 
                                  player_data['dismissal_kind'].isin(['caught', 'bowled', 'lbw', 'stumped', 'hit wicket'])])
        
        return {
            'balls_bowled': balls_bowled,
            'runs_conceded': runs_conceded,
            'wickets': wickets,
            'economy': round(runs_conceded / (balls_bowled / 6), 2) if balls_bowled > 0 else 0,
            'matches': len(player_data['id'].unique())
        }

@st.cache_data  
def get_team_head_to_head(match_data, team1, team2):
    team_matches = match_data[
        ((match_data['Team1'] == team1) & (match_data['Team2'] == team2)) |
        ((match_data['Team1'] == team2) & (match_data['Team2'] == team1))
    ]
    
    if len(team_matches) == 0:
        return None
    
    team1_wins = len(team_matches[match_data['WinningTeam'] == team1])
    team2_wins = len(team_matches[match_data['WinningTeam'] == team2])
    total_matches = len(team_matches)
    
    return {
        'total_matches': total_matches,
        'team1_wins': team1_wins,
        'team2_wins': team2_wins,
        'team1_win_percentage': round(team1_wins / total_matches * 100, 1),
        'team2_win_percentage': round(team2_wins / total_matches * 100, 1)
    }
def predict_score(regressor, batting_team, bowling_team, runs, wickets, overs, runs_last_5, wickets_last_5):
    prediction_array = []
    
    batting_teams = [
        'Chennai Super Kings', 'Delhi Capitals', 'Punjab Kings', 'Kolkata Knight Riders',
        'Mumbai Indians', 'Rajasthan Royals', 'Royal Challengers Bangalore',
        'Sunrisers Hyderabad', 'Gujarat Titans', 'Lucknow Super Giants'
    ]
    prediction_array += [1 if team == batting_team else 0 for team in batting_teams]
    prediction_array += [1 if team == bowling_team else 0 for team in batting_teams]
    prediction_array += [runs, wickets, overs, runs_last_5, wickets_last_5]
    
    prediction_array = np.array([prediction_array])
    pred = regressor.predict(prediction_array)
    
    return int(round(pred[0]))

def encode_powerplay_input(input_data, encode_data):
    input_encoded = {}
    for col in input_data:
        try:
            if col not in ['innings', 'bat1', 'bat2', 'bat3', 'bat4', 'bat5', 'bat6', 'bat7', 'bat8', 'bat9', 'bat10', 'bow1', 'bow2', 'bow3', 'bow4', 'bow5', 'bow6']:
                input_encoded[col] = (encode_data[col][input_data[col]] - min(encode_data[col].values())) / (max(encode_data[col].values()) - min(encode_data[col].values()))
            elif col in ['bat1', 'bat2', 'bat3', 'bat4', 'bat5', 'bat6', 'bat7', 'bat8', 'bat9', 'bat10', 'bow1', 'bow2', 'bow3', 'bow4', 'bow5', 'bow6']:
                input_encoded[col] = (encode_data['Players'][input_data[col]] - min(encode_data['Players'].values())) / (max(encode_data['Players'].values()) - min(encode_data['Players'].values()))
            elif col == 'innings':
                input_encoded[col] = float(input_data[col].strip())
        except Exception as e:
            print(f"Error encoding {col}: {e}")
    return input_encoded

def predict_powerplay_score(model, encode_data, input_data):
    input_norm = encode_powerplay_input(input_data, encode_data)
    test_inp = torch.Tensor(list(input_norm.values()))
    pred = (model(torch.Tensor(test_inp)) * (encode_data['Total_score_max'] - encode_data['Total_score_min'])) + encode_data['Total_score_min']
    rounded_pred = int(round(pred.item()))
    return rounded_pred

def predict_winner(model, historic_data, team1, team2, toss_winner, toss_decision):
    teams = pd.concat([historic_data['Team1'], historic_data['Team2']]).unique()
    team_label_map = {team: idx for idx, team in enumerate(teams)}
    
    team1_encoded = team_label_map[team1]
    team2_encoded = team_label_map[team2]
    toss_winner_encoded = team_label_map[toss_winner]
    toss_decision_encoded = 0 if toss_decision.lower() == 'bat' else 1
    
    input_features = [team1_encoded, team2_encoded, toss_winner_encoded, toss_decision_encoded]
    predicted_winner = model.predict([input_features])[0]
    return predicted_winner

# ---------------------------
# Page Functions
# ---------------------------
def show_data_analysis():
    st.title("📊 IPL Data Analysis Dashboard")
    
    deliveries_data, match_data = load_analysis_data()
    if deliveries_data is None or match_data is None:
        return
    
    match_per_season, season, runs_per_season = preprocess_analysis_data(deliveries_data, match_data)
    
    # Analysis options
    st.sidebar.subheader("Analysis Options")
    show_season_stats = st.sidebar.checkbox("Season Statistics", True)
    show_toss_analysis = st.sidebar.checkbox("Toss Analysis")
    show_team_performance = st.sidebar.checkbox("Team Performance")
    show_venue_analysis = st.sidebar.checkbox("Venue Analysis")
    show_innings_comparison = st.sidebar.checkbox("Innings Comparison")
    show_player_stats = st.sidebar.checkbox("Player Statistics")
    show_batting_records = st.sidebar.checkbox("Batting Records")
    show_bowling_records = st.sidebar.checkbox("Bowling Records")
    show_team_comparison = st.sidebar.checkbox("Team Head-to-Head")
    show_lucky_venue = st.sidebar.checkbox("Team's Lucky Venues")
    
    # Season Statistics
    if show_season_stats:
        st.subheader("📈 Season Statistics")
        fig_matches, fig_runs, fig_runs_per_match = generate_plots(match_per_season, season, runs_per_season)
        
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(fig_matches, use_container_width=True)
        with col2:
            st.plotly_chart(fig_runs, use_container_width=True)
        
        st.plotly_chart(fig_runs_per_match, use_container_width=True)
    
    # Toss Analysis
    if show_toss_analysis:
        st.subheader("🪙 Toss Analysis")
        fig_toss_win, fig_toss_decision, fig_toss_decision_across_season, fig_toss_win_implication = generate_toss_plots(match_data)
        
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(fig_toss_win, use_container_width=True)
        with col2:
            st.plotly_chart(fig_toss_decision, use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(fig_toss_decision_across_season, use_container_width=True)
        with col2:
            st.plotly_chart(fig_toss_win_implication, use_container_width=True)
    
    # Team Performance
    if show_team_performance:
        st.subheader("🏆 Team Performance Analysis")
        fig_total_matches, fig_most_wins, fig_win_percentage = generate_team_performance_plots(match_data)
        
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(fig_total_matches, use_container_width=True)
        with col2:
            st.plotly_chart(fig_most_wins, use_container_width=True)
        
        st.plotly_chart(fig_win_percentage, use_container_width=True)
    
    # Venue Analysis
    if show_venue_analysis:
        st.subheader("🏟️ Venue Analysis")
        fig_venue, venue_stats = generate_venue_analysis(match_data)
        
        col1, col2 = st.columns([2, 1])
        with col1:
            st.plotly_chart(fig_venue, use_container_width=True)
        with col2:
            st.subheader("Venue Statistics")
            st.dataframe(venue_stats[['Venue', 'Matches_Played']], use_container_width=True)
    
    # Innings Comparison
    if show_innings_comparison:
        st.subheader("🔄 Innings Comparison")
        fig_inning1, fig_inning2 = generate_innings_comparison(deliveries_data)
        
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(fig_inning1, use_container_width=True)
        with col2:
            st.plotly_chart(fig_inning2, use_container_width=True)
    
    # Player Statistics
    if show_player_stats:
        st.subheader("👨‍💼 Player Statistics Overview")
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Top Run Scorers")
            st.dataframe(top_run_scorers(deliveries_data), use_container_width=True)
        
        with col2:
            st.subheader("Leading Wicket Takers")
            st.dataframe(leading_wicket_takers(deliveries_data), use_container_width=True)
    
    # Batting Records
    if show_batting_records:
        st.subheader("🏏 Detailed Batting Records")
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Most Balls Faced")
            st.dataframe(most_balls_faced(deliveries_data), use_container_width=True)
            
            st.subheader("Most Fours")
            st.dataframe(most_4s(deliveries_data), use_container_width=True)
        
        with col2:
            st.subheader("Highest Strike Rates (Min 100 balls)")
            st.dataframe(highest_strike_rate(deliveries_data), use_container_width=True)
            
            st.subheader("Most Sixes")
            st.dataframe(most_6s(deliveries_data), use_container_width=True)
    
    # Bowling Records  
    if show_bowling_records:
        st.subheader("🥎 Bowling Analysis")
        
        # Economy rates for bowlers
        bowling_stats = deliveries_data.groupby('bowler').agg({
            'total_runs': 'sum',
            'ball': 'count',
            'dismissal_kind': lambda x: x.notna().sum()
        }).reset_index()
        bowling_stats.columns = ['Bowler', 'Runs_Conceded', 'Balls_Bowled', 'Wickets']
        bowling_stats['Economy'] = (bowling_stats['Runs_Conceded'] / bowling_stats['Balls_Bowled'] * 6).round(2)
        bowling_stats = bowling_stats[bowling_stats['Balls_Bowled'] >= 100].sort_values('Economy').head(10)
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Best Economy Rates (Min 100 balls)")
            st.dataframe(bowling_stats[['Bowler', 'Economy', 'Wickets']], use_container_width=True)
        
        with col2:
            st.subheader("Leading Wicket Takers")
            st.dataframe(leading_wicket_takers(deliveries_data), use_container_width=True)
    
    # Team Head-to-Head
    if show_team_comparison:
        st.subheader("⚔️ Team Head-to-Head Comparison")
        
        team_list = pd.concat([match_data['Team1'], match_data['Team2']]).unique()
        col1, col2 = st.columns(2)
        
        with col1:
            team1 = st.selectbox("Select Team 1", team_list, key="team_comp_1")
        with col2:
            available_teams = [team for team in team_list if team != team1]
            team2 = st.selectbox("Select Team 2", available_teams, key="team_comp_2")
        
        if st.button("Compare Teams"):
            fig_comparison = team_comparison_data(match_data, team1, team2)
            st.plotly_chart(fig_comparison, use_container_width=True)
    
    # Lucky Venues for Teams
    if show_lucky_venue:
        st.subheader("🍀 Team's Lucky Venues")
        
        team_list = pd.concat([match_data['Team1'], match_data['Team2']]).unique()
        selected_team = st.selectbox("Select Team for Venue Analysis", team_list, key="lucky_venue")
        
        if st.button("Analyze Team's Venues"):
            team_venue_wins = match_data[match_data['WinningTeam'] == selected_team]['Venue'].value_counts().head(10)
            
            if len(team_venue_wins) > 0:
                fig_lucky_venue = go.Figure(data=[go.Pie(labels=team_venue_wins.index, values=team_venue_wins.values, hole=.3)])
                fig_lucky_venue.update_traces(hoverinfo='label+percent', textinfo='value', textfont_size=16,
                                            marker=dict(colors=px.colors.qualitative.Set3, line=dict(color='#000000', width=2)))
                fig_lucky_venue.update_layout(title=f"Wins Distribution Across Venues for {selected_team}", title_font_size=24)
                st.plotly_chart(fig_lucky_venue, use_container_width=True)
                
                # Show detailed stats
                st.subheader(f"Detailed Venue Statistics for {selected_team}")
                venue_details = []
                for venue in team_venue_wins.head(5).index:
                    total_matches = len(match_data[
                        ((match_data['Team1'] == selected_team) | (match_data['Team2'] == selected_team)) &
                        (match_data['Venue'] == venue)
                    ])
                    wins = team_venue_wins[venue]
                    win_rate = (wins / total_matches * 100) if total_matches > 0 else 0
                    venue_details.append({
                        'Venue': venue,
                        'Total_Matches': total_matches,
                        'Wins': wins,
                        'Win_Rate': f"{win_rate:.1f}%"
                    })
                
                st.dataframe(pd.DataFrame(venue_details), use_container_width=True)
            else:
                st.warning(f"No data found for {selected_team}")
    
    # Summary Statistics
    if any([show_season_stats, show_toss_analysis, show_team_performance, show_venue_analysis]):
        st.markdown("---")
        st.subheader("📋 Quick Facts")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Matches", len(match_data))
        with col2:
            st.metric("Total Teams", len(pd.concat([match_data['Team1'], match_data['Team2']]).unique()))
        with col3:
            st.metric("Total Venues", len(match_data['Venue'].unique()))
        with col4:
            st.metric("Seasons Covered", f"{match_data['Season'].min()}-{match_data['Season'].max()}")


def show_score_prediction():
    st.title("🏏 IPL Score Prediction")
    st.write("Predict the final score of an IPL innings based on current match situation")
    
    regressor = load_score_prediction_model()
    if regressor is None:
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        batting_team = st.selectbox("Batting Team", [
            'Chennai Super Kings', 'Delhi Capitals', 'Punjab Kings', 'Kolkata Knight Riders',
            'Mumbai Indians', 'Rajasthan Royals', 'Royal Challengers Bangalore',
            'Sunrisers Hyderabad', 'Gujarat Titans', 'Lucknow Super Giants'
        ])
        
        overs = st.number_input("Overs Completed", min_value=0.1, max_value=20.0, value=6.0, step=0.1)
        runs = st.number_input("Current Runs", min_value=0, value=50)
        wickets = st.number_input("Wickets Lost", min_value=0, max_value=10, value=1)
    
    with col2:
        bowling_teams = [
            'Chennai Super Kings', 'Delhi Capitals', 'Punjab Kings', 'Kolkata Knight Riders',
            'Mumbai Indians', 'Rajasthan Royals', 'Royal Challengers Bangalore',
            'Sunrisers Hyderabad', 'Gujarat Titans', 'Lucknow Super Giants'
        ]
        available_bowling_teams = [team for team in bowling_teams if team != batting_team]
        bowling_team = st.selectbox("Bowling Team", available_bowling_teams)
        
        runs_in_prev_5 = st.number_input("Runs in Previous 5 Overs", min_value=0, value=35)
        wickets_in_prev_5 = st.number_input("Wickets in Previous 5 Overs", min_value=0, value=1)
    
    if st.button("🎯 Predict Final Score", type="primary"):
        prediction = predict_score(regressor, batting_team, bowling_team, runs, wickets, overs, runs_in_prev_5, wickets_in_prev_5)
        lower_limit = prediction - 10
        upper_limit = prediction + 5
        
        st.success(f"🎯 **Predicted Score Range: {lower_limit} - {upper_limit}**")
        st.info(f"Most likely score: **{prediction}**")

def show_player_battle():
    st.title("⚔️ Player Battle Analysis")
    st.write("Compare players and teams in head-to-head scenarios")
    
    # Load data first
    deliveries_data, match_data = load_analysis_data()
    if deliveries_data is None or match_data is None:
        st.error("Cannot load cricket data for analysis")
        return
    
    # Get unique players and teams from the data
    all_batsmen = sorted(deliveries_data['batsman'].unique())
    all_bowlers = sorted(deliveries_data['bowler'].unique())
    all_teams = sorted(pd.concat([match_data['Team1'], match_data['Team2']]).unique())
    all_venues = sorted(match_data['Venue'].unique())
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏏 Team Setup")
        batting_option = st.selectbox('Select Batting Team', all_teams)
        batsman_option = st.selectbox('Select Batsman', all_batsmen)
        venue_option = st.selectbox('Select Venue', all_venues)
    
    with col2:
        st.subheader("🥎 Bowling Setup")
        available_bowling_teams = [team for team in all_teams if team != batting_option]
        bowling_option = st.selectbox('Select Bowling Team', available_bowling_teams)
        bowler_option = st.selectbox('Select Bowler', all_bowlers)
    
    if st.button('⚔️ Analyze Battle', type="primary"):
        st.markdown("---")
        st.subheader("📊 Battle Analysis Results")
        
        # Display basic matchup info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.info(f"**🏏 Batting Team:** {batting_option}")
            st.info(f"**👤 Batsman:** {batsman_option}")
        with col2:
            st.info(f"**🥎 Bowling Team:** {bowling_option}")  
            st.info(f"**👤 Bowler:** {bowler_option}")
        with col3:
            st.info(f"**🏟️ Venue:** {venue_option}")
        
        st.markdown("---")
        
        # Head-to-head analysis
        st.subheader("🔥 Head-to-Head: Batsman vs Bowler")
        h2h_stats = analyze_batsman_vs_bowler(deliveries_data, batsman_option, bowler_option)
        
        if h2h_stats:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Runs", h2h_stats['total_runs'])
                st.metric("Balls Faced", h2h_stats['balls_faced'])
            with col2:
                st.metric("Strike Rate", f"{h2h_stats['strike_rate']}%")
                st.metric("Average", h2h_stats['average'])
            with col3:
                st.metric("Fours", h2h_stats['fours'])
                st.metric("Sixes", h2h_stats['sixes'])
            with col4:
                st.metric("Dismissals", h2h_stats['dismissals'])
                
            # Create visualization
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name='Runs Distribution',
                x=['Total Runs', 'Fours (4×)', 'Sixes (6×)'],
                y=[h2h_stats['total_runs'], h2h_stats['fours']*4, h2h_stats['sixes']*6],
                marker_color=['skyblue', 'lightgreen', 'orange']
            ))
            fig.update_layout(
                title=f"{batsman_option} vs {bowler_option} - Run Scoring Pattern",
                xaxis_title="Run Types",
                yaxis_title="Runs",
                template='plotly_white'
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning(f"No direct encounters found between {batsman_option} and {bowler_option}")
        
        st.markdown("---")
        
        # Venue performance analysis
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader(f"🏏 {batsman_option} at {venue_option}")
            batsman_venue_stats = get_player_venue_stats(deliveries_data, match_data, batsman_option, venue_option, is_batsman=True)
            
            if batsman_venue_stats:
                st.metric("Total Runs at Venue", batsman_venue_stats['total_runs'])
                st.metric("Strike Rate", f"{batsman_venue_stats['strike_rate']}%")
                st.metric("Matches Played", batsman_venue_stats['matches'])
                st.metric("Boundaries", f"4s: {batsman_venue_stats['fours']} | 6s: {batsman_venue_stats['sixes']}")
            else:
                st.info(f"No data found for {batsman_option} at {venue_option}")
        
        with col2:
            st.subheader(f"🥎 {bowler_option} at {venue_option}")
            bowler_venue_stats = get_player_venue_stats(deliveries_data, match_data, bowler_option, venue_option, is_batsman=False)
            
            if bowler_venue_stats:
                st.metric("Wickets at Venue", bowler_venue_stats['wickets'])
                st.metric("Economy Rate", bowler_venue_stats['economy'])
                st.metric("Matches Played", bowler_venue_stats['matches'])
                st.metric("Runs Conceded", bowler_venue_stats['runs_conceded'])
            else:
                st.info(f"No data found for {bowler_option} at {venue_option}")
        
        st.markdown("---")
        
        # Team head-to-head
        st.subheader(f"🏆 Team Battle: {batting_option} vs {bowling_option}")
        team_h2h = get_team_head_to_head(match_data, batting_option, bowling_option)
        
        if team_h2h:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Matches", team_h2h['total_matches'])
            with col2:
                st.metric(f"{batting_option} Wins", f"{team_h2h['team1_wins']} ({team_h2h['team1_win_percentage']}%)")
            with col3:
                st.metric(f"{bowling_option} Wins", f"{team_h2h['team2_wins']} ({team_h2h['team2_win_percentage']}%)")
            
            # Team comparison pie chart
            fig_teams = go.Figure(data=[go.Pie(
                labels=[batting_option, bowling_option],
                values=[team_h2h['team1_wins'], team_h2h['team2_wins']],
                hole=.3,
                marker_colors=['lightblue', 'lightcoral']
            )])
            fig_teams.update_layout(
                title=f"Head-to-Head Wins: {batting_option} vs {bowling_option}",
                template='plotly_white'
            )
            st.plotly_chart(fig_teams, use_container_width=True)
        else:
            st.warning(f"No head-to-head matches found between {batting_option} and {bowling_option}")
        
        # Summary insights
        st.markdown("---")
        st.subheader("🎯 Battle Insights")
        
        insights = []
        if h2h_stats:
            if h2h_stats['strike_rate'] > 130:
                insights.append(f"🔥 {batsman_option} has been aggressive against {bowler_option} with a strike rate of {h2h_stats['strike_rate']}%")
            elif h2h_stats['strike_rate'] < 100:
                insights.append(f"🛡️ {bowler_option} has been effective against {batsman_option}, restricting the strike rate to {h2h_stats['strike_rate']}%")
                
        if batsman_venue_stats and batsman_venue_stats['strike_rate'] > 140:
            insights.append(f"🏟️ {batsman_option} loves playing at {venue_option} with a strike rate of {batsman_venue_stats['strike_rate']}%")
            
        if bowler_venue_stats and bowler_venue_stats['economy'] < 7:
            insights.append(f"🎯 {bowler_option} is economical at {venue_option} with an economy of {bowler_venue_stats['economy']}")
            
        if team_h2h and team_h2h['team1_win_percentage'] > 60:
            insights.append(f"👑 {batting_option} dominates {bowling_option} historically with {team_h2h['team1_win_percentage']}% win rate")
        elif team_h2h and team_h2h['team2_win_percentage'] > 60:
            insights.append(f"👑 {bowling_option} dominates {batting_option} historically with {team_h2h['team2_win_percentage']}% win rate")
            
        if insights:
            for insight in insights:
                st.success(insight)
        else:
            st.info("Analysis complete! The matchup appears to be evenly balanced based on available data.")

def show_powerplay_prediction():
    st.title("⚡ Powerplay Score Prediction")
    st.write("Predict cricket score using advanced neural network model")
    
    model_data = load_powerplay_model()
    if model_data[0] is None or model_data[1] is None:
        return
    
    loaded_model, encode_data = model_data
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏟️ Match Setup")
        venue = st.selectbox("Venue", list(encode_data['venue'].keys()))
        innings = st.selectbox("Innings", ["1", "2"])
        batting_team = st.selectbox("Batting Team", list(encode_data['batting_team'].keys()))
        available_bowling_teams = [team for team in encode_data['bowling_team'].keys() if team != batting_team]
        bowling_team = st.selectbox("Bowling Team", available_bowling_teams)
    
    with col2:
        st.subheader("👥 Team Composition")
        st.write("**Batsmen**")
        batsmen = []
        for i in range(1, 6):  # Showing first 5 batsmen for UI simplicity
            batsman = st.selectbox(f"Batsman {i}", list(encode_data['Players'].keys()), key=f"bat{i}")
            batsmen.append(batsman)
        
        st.write("**Bowlers**")
        bowlers = []
        for i in range(1, 4):  # Showing first 3 bowlers for UI simplicity
            bowler = st.selectbox(f"Bowler {i}", list(encode_data['Players'].keys()), key=f"bow{i}")
            bowlers.append(bowler)
    
    # For full model, we need all 10 batsmen and 6 bowlers
    # Using first selections repeated for missing positions
    while len(batsmen) < 10:
        batsmen.append(batsmen[0])
    while len(bowlers) < 6:
        bowlers.append(bowlers[0])
    
    if st.button("⚡ Predict Powerplay Score", type="primary"):
        input_data = {
            'venue': venue,
            'innings': innings,
            'batting_team': batting_team,
            'bowling_team': bowling_team,
        }
        
        # Add all batsmen and bowlers
        for i, batsman in enumerate(batsmen, 1):
            input_data[f'bat{i}'] = batsman
        for i, bowler in enumerate(bowlers, 1):
            input_data[f'bow{i}'] = bowler
        
        try:
            prediction = predict_powerplay_score(loaded_model, encode_data, input_data)
            st.success(f"⚡ **Predicted Powerplay Score: {prediction}**")
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

def show_winner_prediction():
    st.title("🏆 Match Winner Prediction")
    st.write("Predict the winner of an IPL match based on teams and toss details")
    
    model_data = load_winner_prediction_model()
    if model_data[0] is None or model_data[1] is None:
        return
    
    model, historic_data = model_data
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏏 Match Teams")
        team1 = st.selectbox('Team 1', historic_data['Team1'].unique())
        available_team2 = [team for team in historic_data['Team2'].unique() if team != team1]
        team2 = st.selectbox('Team 2', available_team2)
    
    with col2:
        st.subheader("🪙 Toss Details")
        toss_winner = st.selectbox('Toss Winner', [team1, team2])
        toss_decision = st.selectbox('Toss Decision', ['bat', 'field'])
    
    if st.button('🏆 Predict Winner', type="primary"):
        try:
            predicted_winner = predict_winner(model, historic_data, team1, team2, toss_winner, toss_decision)
            st.success(f"🏆 **Predicted Winner: {predicted_winner}**")
            
            # Additional insights
            st.info("📊 **Match Analysis:**")
            st.write(f"• **Team 1:** {team1}")
            st.write(f"• **Team 2:** {team2}")
            st.write(f"• **Toss Winner:** {toss_winner}")
            st.write(f"• **Toss Decision:** {toss_decision.title()}")
            
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

# ---------------------------
# Main Application
# ---------------------------
def main():
    # Sidebar Navigation
    st.sidebar.title("🏏 IPL Dashboard")
    st.sidebar.markdown("---")
    
    page = st.sidebar.selectbox(
        "Choose a feature:",
        [
            "📊 Data Analysis",
            "🏏 Score Prediction", 
            "⚔️ Player Battle",
            "⚡ Powerplay Prediction",
            "🏆 Winner Prediction"
        ]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        **About this Dashboard:**
        
        This comprehensive IPL analytics platform combines:
        - Historical data analysis
        - Machine learning predictions
        - Player comparisons
        - Match outcome forecasting
        
        Select a feature from above to get started!
        """
    )
    
    # Route to appropriate page
    if page == "📊 Data Analysis":
        show_data_analysis()
    elif page == "🏏 Score Prediction":
        show_score_prediction()
    elif page == "⚔️ Player Battle":
        show_player_battle()
    elif page == "⚡ Powerplay Prediction":
        show_powerplay_prediction()
   # elif page == "🏆 Winner Prediction":
      #  show_winner_prediction()

if __name__ == "__main__":
    main()