# Topic Modelling Experiments

This project focuses on the question: Can a topic model distinguish between contentful and non-contentful words? That is, topic models tend to suffer from overly common words taking up a large portion of the probability space, and from uncommon words mostly taking up space. Given a topic model, can we distinguish these three classes of words? If we can, can this help us with other tasks?

* If we remove the non-contentful words and train a new topic model, does it perform better?
* Can we identify synonyms better? 
* Can we cluster topics better?

Of course, these also need to be compared against a baseline. For removing words, we will just look at usage thresholds. For the others, we want to look at the default topic model.

## The Data

Let's go with a couple different datasets.
* 500k reddit comments, randomly chosen from March 2017
* 50k reddit comments from the 20 most common subreddits from March 2017:
1. AskReddit
2. politics
3. The_Donald
4. worldnews
5. nba
6. RocketLeagueExchange
7. pics
8. funny
9. videos
10. gaming
11. NintendoSwitch
12. leagueoflegends
13. news
14. Overwatch
15. Cricket
16. todayilearned
17. movies
18. SquaredCircle
19. pcmasterrace
20. gifs

## Synonyms
This is maybe the best place to start, since it produces output that is easiest to interpret. This will be based on a 100-topic topic model. First, the gensim model .get_topics() function returns the probability distribution of words across each topic, that is the sum across words is 1. We might ask ourselves what happens if we sum across topics, which results in more or less a usage list:

|the|3.055|
|and|1.156|
|for|0.784|
|this|0.755|
|that|0.601|

Actually you know what, I'm just going to switch to having these posts as latex docs in their respective folders

