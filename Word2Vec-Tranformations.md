If I create word embeddings from the reddit data, how do those embeddings change over time?

First, the data:
49,950 reddit comments from 3/1/2017 ("batch 0")
49,949 reddit comments from 3/1/2017 ("batch 1"), disjoint from batch 0 (in ID)

I've heard that if you run word2vec twice on the same data, the embeddings you get should just be orthogonal transformations of each-other. So let's train four embeddings: X, Y, and Z on batch 0, and W on batch 1. I take the embeddings for the 50,000 most common words, however since those are different for different datasets, I'll only be looking at the 26,307 words that are in the top 50k for both batch 0 and batch 1. Thus, X, Y, Z, and W are all 26,307 x 128 matrices, as each word is embedded into R^128. 

First, let's look at the transformation A: X→Y, found by least-squares XA = Y. Now, what does this matrix look like? When I figure out how to put images in here, there'll be images. The heatmap of the matrix doesn't look very interesting, as is somewhat expected. However, looking at the eigenvalues, we see something somewhat interesting: the magnitude of the eigenvalues are less than 0.12. In fact, this is more than interesting, but rather problematic.