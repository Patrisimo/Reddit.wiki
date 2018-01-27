Casual Friday means time to do a small project I've been thinking about for a bit. The definition of "word" is something that's always a little tricky; with text processing we tend to just settle on alpha(betic/numeric) characters (and interior punctuation, sometimes) surrounded by whitespace or punctuation. However, there are some difficult questions, linguistically, regarding how many words some things are:

* ice cream, french fry
* notwithstanding, wherewithall
* Puerto Rico, United States of America
* didn't, couldn't

This question mostly lies in Syntax, I would think. In essence, we're asking whether the 'ice' in 'ice cream' modifies the meaning as a morpheme or as an adjective. However, maybe a stupid test can show how many words people consider a word to be. I want to look at typical sentence length for reddit comments, in terms of number of whitespace-separated tokens. The idea is that if "ice cream" is mentally thought of as one word, then sentences containing "ice cream" will have one more token on average, since "ice cream" bats above its average. 

## The data

This is the 20News reddit data from the Topics page: 1 million reddit comments from March 2017. These should mostly be in English, given the subreddits represented, however I'm going to clean a little more by filtering all '[removed]' and zero-length posts, which appears to affect the 20 subreddits fairly evenly, and lowers the total number of messages to just over 950,000. 

## 