#User-based Song Recommender

import os

import streamlit as st
import pandas as pd
import numpy as np

import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

from annoy import AnnoyIndex

import plotly.express as px
import plotly.graph_objects as go

from huggingface_hub import snapshot_download

#backend
st.set_page_config(page_title="Song Recommender")


auth = SpotifyClientCredentials(client_id=st.secrets['spotify']['client_id'],
                                client_secret=st.secrets['spotify']['client_secret'])

sp = spotipy.Spotify(auth_manager=auth)

@st.cache_resource(show_spinner='Downloading neccesary files...')
def download_files():
    dir =  snapshot_download(repo_id='byang29/User-based_Song_Recommender')
    return {
        'model_100_400_dir': os.path.join(dir, 'model-400.ann'),
        'projection_dir': os.path.join(dir, 'projection.npy'),
        'song_ids_dir': os.path.join(dir, 'song_ids.npy'),
        'song_database_dir': os.path.join(dir, 'song_database.csv')
    }

files = download_files()

model_100_400 = AnnoyIndex(100, 'angular')
model_100_400.load(files['model_100_400_dir'])

song_ids = np.load(files['song_ids_dir']).tolist()

st.session_state.track = None

def render_card(class_name, width, cover, track, artist):
    st.markdown(f"""
    <style>
    .{class_name} {{
        border: 4px solid #2AEA4B;
        border-radius: 20px;
        margin: auto;
        padding: 15px;
        width: {width}px;
        height: 'auto';
        background-color: #25262b;
        text-align: center;
        margin-bottom: 20px;
    }}
    .{class_name} img {{
        width: 60%;
        border-radius: 15px;           
        display: block;                 
        margin: 0 auto 10px auto;       
    }}
    .{class_name} .title {{
        font-size: 24px;
        font-weight: bold;
        text-align: center;
        color: 'white';
        margin-bottom: 5px;
    }}
    .{class_name} .artist {{
        font-size: 16px;
        color: #2AEA4B;
        margin-bottom; 30px
    }}
    </style>
       
    <div class='{class_name}'>
        <img src='{cover}' />
        <div class='title'>{track}</div>
        <div class='artist'>{artist}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('''
<style>
.stButton > button {
        border: 2px solid #2AEA4B;
        background-color: #25262b;
    }
    </style>''', unsafe_allow_html=True)

df = pd.read_csv(files['song_database_dir'])

def get_recommendations():
    if st.session_state.track:
        selected_song = song_ids.index(st.session_state.track)
        neighbors = st.session_state.nn_model.get_nns_by_item(selected_song, st.session_state.num_recs+1)[1:]

        st.session_state.recs = [
            (
                sp.search(q=f'track: {song_ids[i]} artist: {df.loc[df['trackname'] == song_ids[i], 'artistname'].values[0]}', type='track', limit=1)['tracks']['items'][0]['album']['images'][0]['url'],
                song_ids[i],
                df.loc[df['trackname'] == song_ids[i], 'artistname'].values[0]
            )
            for i in neighbors]

    else:
        st.session_state.recs = None

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1000px;  
        padding-left: 2rem;
        padding-right: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

if 'show_recs' not in st.session_state:
    st.session_state.show_recs = False

st.session_state.projection = np.load(files['projection_dir'])
#webpage start

st.set_page_config(page_title='User-powered Song Recommender', initial_sidebar_state='auto')

st.title('User-Powered Song Recommender')
st.write('Below is a project which incorporates 150k+ user playlists. Confused? Look at the **About** page.' )

st.session_state.nn_model = model_100_400

input = st.text_input(label='**Song Input**',placeholder='Start typing your song name...')

empty_card = st.empty()

if not input:
    with empty_card:
        render_card('song-card', 650, sp.track('2Rd4eJ4KwXQQn2sMSToyUM')['album']['images'][0]['url'], 'No Track Selected', '')

else:

    query = df[df['trackname'].str.contains(input, case= False)]
    options = query['trackname'] + ' by ' + query['artistname']
    selected = st.selectbox('**Results:**', options, placeholder='No matches found')

    st.session_state.track, st.session_state.artist = selected.split(' by ', 1)
    search = sp.search(q=f'track: {st.session_state.track}; artist: {st.session_state.artist}', type='track', limit=1)

    cover = search['tracks']['items'][0]['album']['images'][0]['url']

    with empty_card:
        render_card('song-card', 650, cover, st.session_state.track, st.session_state.artist)

col1, col2 = st.columns([1, 4], vertical_alignment='bottom')

with col1:
    st.number_input('Number of Recommendations', 1, 30, step=1, label_visibility='collapsed', key='num_recs')

with col2:
    if st.button(f'**Generate Recommendations**', width='stretch', on_click=get_recommendations()):
        st.session_state.show_recs = True

if st.session_state.show_recs == True and 'recs' in st.session_state and st.session_state.recs:
    if st.session_state.num_recs >= 3:
        cols = st.columns(3)
    elif st.session_state.num_recs == 2:
        cols = st.columns(2)
    else:
        cols = st.columns(1)
    for i, (cover, track, artist) in enumerate(st.session_state.recs):
        if i % 3 == 0:
            st.columns(3, gap='small')

        with cols[i % 3]:
            render_card('rec-card', 650 if st.session_state.num_recs == 1 else 455 if st.session_state.num_recs == 2 else 300, cover, track, artist)

#backend proj
def truncate(label, max_char):
    if len(label) >= max_char:
        return label[:max_char] + '...'
    else:
        return label

current_model_id = model_100_400
nondupe_df = df.drop_duplicates(subset='trackname', keep='first')
track_to_artist = dict(zip(nondupe_df['trackname'], nondupe_df['artistname']))

if ('proj_df' not in st.session_state or st.session_state.get('proj_model_id') != current_model_id):
    st.session_state.proj_df = pd.DataFrame(st.session_state.projection, columns=['x', 'y', 'z'])
    st.session_state.proj_df['trackname'] = song_ids
    st.session_state.proj_df['artistname'] =  st.session_state.proj_df['trackname'].map(track_to_artist)
    st.session_state['proj_model_id'] = current_model_id

    if 'random_indices' in st.session_state:
        st.session_state.random_sample = st.session_state.proj_df.loc[st.session_state.random_indices]
        st.session_state.random_sample['Artist'] = st.session_state.random_sample['artistname'].apply(
            lambda x: truncate(x, 40))

if 'random_indices' not in st.session_state:
    st.session_state.random_indices =  st.session_state.proj_df.sample(5000).index
    st.session_state.random_sample = st.session_state.proj_df.loc[st.session_state.random_indices]
    st.session_state.random_sample['Artist'] = st.session_state.random_sample['artistname'].apply(
        lambda x: truncate(x, 40))

def generate_sample():
    st.session_state.random_indices = st.session_state.proj_df.sample(5000).index
    st.session_state.random_sample = st.session_state.proj_df.loc[st.session_state.random_indices]
    st.session_state.random_sample['Artist'] = st.session_state.random_sample['artistname'].apply(lambda x: truncate(x, 40))

#frontend proj
st.title('Vector Space Visualization of Songs')
st.toggle('Highlight Recommended Songs', key='highlight_toggle')

kwargs = {}
if st.session_state.highlight_toggle == True:
    kwargs['color_discrete_sequence'] = ['lightgray']
    kwargs['opacity'] = 0.03
else:
    kwargs['color'] = 'Artist'

@st.cache_data
def create_plot(df, kwargs):
    scatter_plot = px.scatter_3d(df, x='x', y='y',z='z',hover_name='trackname',hover_data='Artist', **kwargs)
    return scatter_plot

scatter_plot = create_plot(st.session_state.random_sample, kwargs)

if st.session_state.highlight_toggle == True and 'recs' in st.session_state and st.session_state.recs:
    st.session_state.selected_df = st.session_state.proj_df[(st.session_state.proj_df['trackname']== st.session_state.track) & (st.session_state.proj_df['artistname']== st.session_state.artist)]
    scatter_plot.add_trace(go.Scatter3d(
        x = st.session_state.selected_df['x'], y = st.session_state.selected_df['y'], z = st.session_state.selected_df['z'],mode = 'markers+text', marker=dict(size=6,color='blue'),hoverinfo='text',hovertext=st.session_state.selected_df['trackname'], name='Selected Song'
    ))

    rec_tracknames = [i[1] for i in st.session_state.recs]
    st.session_state.rec_df =  st.session_state.proj_df[ st.session_state.proj_df['trackname'].isin(rec_tracknames)]
    scatter_plot.add_trace(go.Scatter3d(
        x = st.session_state.rec_df['x'], y = st.session_state.rec_df['y'], z = st.session_state.rec_df['z'], mode = 'markers+text', marker=dict(size=6,color='red'),hoverinfo='text',hovertext=st.session_state.rec_df['trackname'], name='Recommendations'
    ))

scatter_plot.update_layout(legend=dict(x=0.99,y=0.99,orientation='v'))

st.plotly_chart(scatter_plot,use_container_width=True)

st.button('Regenerate Sample', on_click=generate_sample)

