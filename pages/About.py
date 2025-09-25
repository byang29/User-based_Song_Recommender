import streamlit as st

st.title('**About**')

st.subheader('Project Overview')
st.write('This project provides song recommendations by leveraging other user\'s playlists. In addition, it visualizes the similarity between songs in a 3d scatter plot, allowing you to search, sample, and explore how different songs cluster together.')

st.subheader('How it works')
st.write('Songs are embedded into vectors in a high-dimensional space, allowing each direction to represent a semantic relationship. As such, similar songs are close to each other. For example, the vector of Dvořák\'s Rusalka, **Act 1 Song to the Moon** and Debussy\'s **Claire de Lune** are both in the classical genre and expressions of the moon, giving them similar vectors.')

st.subheader('Development')
st.write('150k+ user playlists were taken and fed into 2 Word2Vec models, one with a dimensionality of **100** and one with **300** (***300 model and vector representations are not included due to insufficient memory in Streamlit Cloud***)git , to generate the vectors for each song. These vectors were then fit into Spotify\'s Annoy Algorithm, a nearest neighbor\'s algorithm, for computation efficiency over Gensim\'s default ***most_similar***. The parameter for the number of trees was tuned for 0.9+ in recall while maintaining a query speed of less than 7 ms across 100 samples of 5 songs. Finally, these vectors are visualized using UMAP for dimensionality reduction and plotted using plotly.' )

st.subheader('Contact')
st.write('Brandon Yang  \nbyang18@g.ucla.edu  \nlinkedin.com/in/brandon-yang-a05a18270 \nhttps://github.com/byang29')