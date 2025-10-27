# Starter code for Homework 2.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Problem setup

data: pd.DataFrame = pd.read_csv("fake_healthcare_dataset_sample100.csv")

# names of public identifier columns
pub = ["age", "sex", "blood", "admission"]

# variable to reconstruct
target = "result"


def execute_subsetsums_exact(predicates):
    """Count the number of patients that satisfy each predicate.
    Resembles a public query interface on a sequestered dataset.
    Computed as in equation (1).

    :param predicates: a list of predicates on the public variables
    :returns a 1-d np.ndarray of exact answers the subset sum queries"""
    return data[target].values @ np.stack([pred(data) for pred in predicates], axis=1)


def make_random_predicate():
    """Returns a (pseudo)random predicate function by hashing public identifiers."""
    prime = 2003
    desc = np.random.randint(prime, size=len(pub))
    # this predicate maps data into a 1-d ndarray of booleans
    #   (where `@` is the dot product and `%` modulus)
    return lambda data: ((data[pub].values @ desc) % prime % 2).astype(bool)

# Assignment Functions

# Reconstruction Attack (1a)
def reconstruction_attack(data_pub, predicates, answers):
    """Reconstructs a target column based on the `answers` to queries about `data`.

    :param data_pub: data of length n consisting of public identifiers
    :param predicates: a list of k predicate functions
    :param answers: a list of k answers to a query on data filtered by the k predicates
    :return 1-dimensional boolean ndarray"""

    n = len(data_pub)
    k = len(predicates)
    """ 
    The mask is a list of vectors of 0's and 1's (falses and trues) built by applying predicates (ex: sex == 1), 
    row by row to the public data. np.stack simply combines the vectors from mask and turns them into a matrix where each row is one 
    predicate and each column is one patient. Stacked vertically (axis=0) so each vector becomes a row in A. A is the matrix of 0's and 1's."""
    masks = [pred(data_pub).astype(int) for pred in predicates]
    A = np.stack(masks, axis=0)

    # Solve A @ s = answers for s (least squares)
    """Answers is an array of subset sums on the results column. For example, for if predicates are sex == 1 and age < 40, then answers will be [15,20]
    ( meaning 15 abnormal results for sex == 1 and 20 for age < 40). The formula is answers (a) = A (matrix) @ s (unknown private vector). We are solving for s by using
    least-squares minimization to find the best-fit approximation that minimizes the squared error between observed answers and predicted sums from A @ s."""
    s_guess = np.linalg.lstsq(A, answers, rcond=None)[0]
    #Round to booleans 
    s_recon = (s_guess >= 0.5).astype(bool)
    return s_recon
    pass


# Defense functions (1b)
def execute_subsetsums_round(R, predicates):
    """rounds each result to nearest multiple of R. R is the multiple granularity (R=2 rounds 1,2,3 to 0,2,4).
       Smaller R means weak defense, high utility and Large means vice versa"""
    exact_answers = execute_subsetsums_exact(predicates)
    return np.round(exact_answers / R) * R # Nearest multiple of R


def execute_subsetsums_noise(sigma, predicates):
    """Adds independent Gaussian noise of mean zero and variance signma sqared to each result
       Gaussian noise is made of generated random numbers in normal distribution (mean=0, std=sigma)
       Sigma is the standard deviation from mean for gaussian noise generation. Small sigma means weaker
       defense, higher utility, larger means vice versa. """
    exact_answers = execute_subsetsums_exact(predicates)
    noise = np.random.normal(0, sigma, len(exact_answers))  # Generates random normal numbers 
    return exact_answers + noise # Add noise

def execute_subsetsums_sample(t, predicates):
    """given a parameter t, approximate the subset sums by computing on a random subsample (t instead of all 100)
       then scale up to estimate the full sum. t is subsample size, small t = high variance/privac, large means vice versa"""
    n = len(data)
    sample_indices = np.random.choice(n, t, replace=False)  # randomly pick t unique integers - Random t patients - to use as index 
    sample_data = data.iloc[sample_indices] # selects rows from full data using sample index - creates t-row subsample dataframe (the data for sample_indices patients)
    sample_secrets = sample_data[target].values # extract result values from sample data subframe (array of 0's and 1's)
    sample_masks = np.stack([pred(sample_data) for pred in predicates], axis=1) # aply each predicate to sample_data, (array of 0's and 1's), stack into matrix
    sample_sums = sample_secrets @ sample_masks # dot product sample_secrets array with sample_mask matrix to get sums on samples (how many result==1 on predicates)
    return sample_sums * (n / t)  # Scale to estimate full sum


# Test functions (1c)
# i
def rmse(approx_answers, exact_answers):
    """Compute Root Mean Squared Error between approx and exact answers."""
    return np.sqrt(np.mean((approx_answers - exact_answers)**2)) # measure and return how much approx and exact answers deviate from each other

def attack_success(recon, true_result):
    """Fraction of correctly reconstructed result values.""" 
    return np.mean(recon == true_result) # measure and return how well attack guesses result

# ii
def run_defense_experiment(defense_name, defense_func, params=range(1, 101), n_trials=10, n_queries=200):
    """Generic runner for defense experiments: Vary param, 10 trials, avg RMSE/success, plot."""
    # initialize rmse list and success list
    rmse_list = []
    success_list = []
    # Loop to vary parameter (R = 1, then R = 2, etc..)
    for param in params:
        # reset trial accumulators
        rmse_trials = []
        success_trials = []
        # run n_trials (10) experiments 
        for trial in range(n_trials):
            np.random.seed(trial + param)  # seed unique random per trial/param combo, ensuring independent runs
            predicates = [make_random_predicate() for _ in range(n_queries)] # create 200 random predicates
            exact_answers = execute_subsetsums_exact(predicates) # get true subset sums on full results
            approx_answers = defense_func(param, predicates) # run defense 
            rmse_val = rmse(approx_answers, exact_answers) # get accuracy of approx answers using exact answers
            recon = reconstruction_attack(data[pub], predicates, approx_answers) # get bool vector of 100 reconstructed results
            success_val = attack_success(recon, data[target].astype(bool)) # get fraction of 100 bits matching true result (percentage correct)
            # apprend rmse and success trials to lists
            rmse_trials.append(rmse_val)
            success_trials.append(success_val)
        # append new rmse lists to rmse trails list
        rmse_list.append(np.mean(rmse_trials))
        success_list.append(np.mean(success_trials))
    
    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(params, rmse_list, label='Avg RMSE', color='blue')
    plt.plot(params, success_list, label='Avg Success', color='red')
    plt.axhline(y=majority_fraction, color='green', linestyle='--', label='Majority Baseline')
    plt.xlabel(defense_name.capitalize() + ' Param')
    plt.ylabel('Value')
    plt.title(f'{defense_name.capitalize()} Defense: Accuracy vs. Success')
    plt.legend()
    plt.grid(True)
    plt.show()
    print(f"{defense_name.capitalize()} plot generated—screenshot for report.")
    return rmse_list, success_list


if __name__ == "__main__":
    # # EXAMPLE: writing and using predicates
    # num_female_patients, num_emergency_admits = execute_subsetsums_exact([
    #     lambda data: data['sex'] == 1,      # "is-female" predicate
    #     lambda data: data['admission'] == 2,  # "had emergency admission" predicate
    # ])

    # print(num_female_patients)
    # print(num_emergency_admits)
    # # EXAMPLE: making and using a random predicate
    # example_predicate = make_random_predicate()
    # num_patients_that_matched_random_predicate = execute_subsetsums_exact([example_predicate])
    # print(num_patients_that_matched_random_predicate)

    # # The boolean mask from applying the example predicate to the data:
    # example_predicate_mask = example_predicate(data)


    # """ Test Reconstruction Attacks """
    # # Test reconstruction_attack with 2n random queries on exact answers
    # n = 100 # number of patients /rows in dataset
    # np.random.seed(42)  # For reproducibility
    # predicates = [make_random_predicate() for _ in range(2 * n)] # Create list of 200 lambda functions (random boolean predicates)
    # answers = execute_subsetsums_exact(predicates) # compute exact subset sums for all predicates (how many abnormals for each predicate)
    # data_pub = data[pub] # create public data (what the attackers will have access to)
    # true_result = data[target].astype(bool) # extract true private results from data (vector of 100 0's and 1's, set to boolean type)
    # recon = reconstruction_attack(data_pub, predicates, answers) # Call reconstruction attack to get reconstructed boolean array (s_guess)
    # success_fraction = np.mean(recon == true_result) # Compute correctness fraction (1.0 = 100% correctness)
    # all_correct = np.all(recon == true_result) # check if every element matches (true if all corrrect, false if otherwise)
    # print(f"Success fraction: {success_fraction}") # Print success fraction (aim is 1.0)
    # print(f"All correct: {all_correct}") # Print all correct (aim is true)
    # """ End Test Reconstruction Attacks """


    """ Vary Experiments and Plot (1cii)"""
    # Majority baseline (baseline success rate) - used later to plot the "random" line
    majority_fraction = max(np.mean(data[target] == 0), np.mean(data[target] == 1))

    params = range(1, 101) # Integers 1 to n=100
    n_queries = 200 # 2n random predicates
    n_trials = 10 # 10 trials as required

    # Rounding (R)
    _, success_round = run_defense_experiment('rounding', execute_subsetsums_round, params, n_trials, n_queries)

    # Noise (σ)
    _, success_noise = run_defense_experiment('noise', execute_subsetsums_noise, params, n_trials, n_queries)

    # Sampling (t)
    _, success_sample = run_defense_experiment('sampling', execute_subsetsums_sample, params, n_trials, n_queries)
    """ End Vary Experiments and Plot """


    """ Trade-off Comparison and Transition Identification """
    # Compute transitions (param where success < majority baseline)
    print("\nTransition Points (first param where success < majority):")
    # Rounding
    transition_round = next((R for R in params if success_round[R-1] < majority_fraction), None)
    print(f"Rounding: R={transition_round} (success drops from ~1.0 to ~{majority_fraction} at R~5-15)")

    # Noise
    transition_noise = next((sigma for sigma in params if success_noise[sigma-1] < majority_fraction), None)
    print(f"Noise: σ={transition_noise} (success drops from ~1.0 to ~{majority_fraction} at σ~3-5)")

    # Sampling
    transition_sample = next((t for t in params if success_sample[t-1] < majority_fraction), None)
    print(f"Sampling: t={transition_sample} (success drops from ~1.0 to ~{majority_fraction} at t~40-60)")
    """ End Trade-off Comparison and Transition Identification """

