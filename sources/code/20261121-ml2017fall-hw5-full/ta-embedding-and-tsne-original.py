# Transcribed from TA slides 13-15. Original calls retained.
# np is added here as the import needed by the visible snippets.
import numpy as np

def extract_visible_layers(model):
    # get embedding (TA slide 13)
    user_emb = np.array(model.layers[2].get_weights()).squeeze()
    print('user embedding shape:',user_emb.shape)
    movie_emb = np.array(model.layers[3].get_weights()).squeeze()
    print('movie embedding shape:',movie_emb.shape)
    np.save('user_emb.npy', user_emb)
    np.save('movie_emb.npy', movie_emb)

def draw_bh_original(x,y):
    # TA slide 14 names this function draw; renamed to keep both versions.
    from matplotlib import pyplot as plt
    from tsne import bh_sne
    y = np.array(y)
    x = np.array(x,dtype=np.float64)
    # perform t-SNE embedding
    vis_data = bh_sne(x)
    # plot the result
    vis_x = vis_data[:, 0]
    vis_y = vis_data[:, 1]
    cm = plt.cm.get_cmap('RdYlBu')
    sc = plt.scatter(vis_x, vis_y, c=y, cmap=cm)
    plt.colorbar(sc)
    plt.show()

def draw_sklearn_original(x,y):
    # TA slide 15 also names this function draw.
    from matplotlib import pyplot as plt
    from sklearn.manifold import TSNE
    y = np.array(y)
    x = np.array(x,dtype=np.float64)
    # perform t-SNE embedding
    vis_data = TSNE(n_components=2).fit_transform(x)
    # plot the result
    vis_x = vis_data[:, 0]
    vis_y = vis_data[:, 1]
    cm = plt.cm.get_cmap('RdYlBu')
    sc = plt.scatter(vis_x, vis_y, c=y, cmap=cm)
    plt.colorbar(sc)
    plt.show()
