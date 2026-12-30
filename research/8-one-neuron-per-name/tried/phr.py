"""Several ways to ask for the same fact. The first list is used to make a neuron, the second only to test it."""
P = {
 "author": (["Who is the author of {}?", "Who wrote {}?", "{} was written by which author?"], ["Which writer created {}?", "I just finished {}. Who wrote it?"]),
 "director": (["Who was the director of {}?", "Who directed {}?", "{} was directed by whom?"], ["Which filmmaker made {}?", "I watched {} yesterday. Who directed it?"]),
 "screenwriter": (["Who was the screenwriter for {}?", "Who wrote the screenplay of {}?", "{} was scripted by whom?"], ["Name the person who wrote the script for {}.", "I watched {} yesterday. Who wrote its screenplay?"]),
 "producer": (["Who was the producer of {}?", "Who produced {}?", "{} was produced by whom?"], ["Name the producer behind {}.", "I like {}. Who produced it?"]),
 "composer": (["Who was the composer of {}?", "Who composed {}?", "The music of {} was composed by whom?"], ["Name the person who composed {}.", "I like {}. Who is its composer?"]),
 "genre": (["What genre is {}?", "Which genre does {} belong to?", "{} belongs to what genre?"], ["How would you classify the genre of {}?", "I found {}. What genre is it?"]),
 "country": (["In what country is {}?", "Which country is {} in?", "{} is located in which country?"], ["Name the country where {} is found.", "I want to visit {}. What country is that in?"]),
 "capital": (["What is the capital of {}?", "Which city is the capital of {}?", "{} has what city as its capital?"], ["Name the capital city of {}.", "I am reading about {}. What is its capital?"]),
 "capital of": (["What is {} the capital of?", "{} is the capital of what?", "Which place has {} as its capital?"], ["Of which region is {} the capital?", "I visited {}. What is it the capital of?"]),
 "place of birth": (["In what city was {} born?", "Where was {} born?", "{} was born in which city?"], ["What is the birthplace of {}?", "I am reading about {}. In which city was this person born?"]),
 "father": (["Who is the father of {}?", "Who was {}'s father?", "{} is the child of which man?"], ["Name the father of {}.", "I am reading about {}. Who was the father?"]),
 "mother": (["Who is the mother of {}?", "Who was {}'s mother?", "{} is the child of which woman?"], ["Name the mother of {}.", "I am reading about {}. Who was the mother?"]),
 "sport": (["What sport does {} play?", "Which sport is {} associated with?", "{} plays what sport?"], ["Name the sport of {}.", "I heard of {}. What sport is that about?"]),
 "occupation": (["What is {}'s occupation?", "What does {} do for a living?", "{} works as what?"], ["What is the job of {}?", "I heard of {}. What is this person's profession?"]),
 "religion": (["What is the religion of {}?", "Which religion does {} belong to?", "{} follows which religion?"], ["Name the faith of {}.", "I am reading about {}. What is the religion?"]),
}
def items(it, which):
    """which: 0 = the ways used to make the neuron, 1 = the ways kept for the test"""
    out = []
    for t in P[it["prop"]][which]: a = t.index("{}"); out.append(dict(it, q=t.replace("{}", it["sub"]), a=a))
    return out
