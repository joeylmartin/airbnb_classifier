
# AirBNB listings classification model

This classifier was done for COMP0165. Public listings data from AirBNB was used to train a model to seperate regular hosts and "ghost hotel" operators.

A Gaussian mixture and kernel density estimator were used for density estimation. Weights for a "commercialisation score" were optimized to maximize Cohen's d for seperation of users. 

Insights into "ghost hotel" operators (who are an intangible, bipartisanly-unpopular group) were interesting: their listings cluster in lower-density, older neighbourhoods. Affordability is uncorrelated.

The accuracy and insights from the classifier persisted across datasets (London, Paris), but the Bonferroni Correction should still be considered. 