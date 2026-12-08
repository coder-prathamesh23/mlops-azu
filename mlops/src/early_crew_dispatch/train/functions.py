"""
functions.py

This is utility script contains different functions used commonly by other code files.
"""

from collections import OrderedDict
import re

from dateutil.parser import parse
import numpy as np


def is_date(string, fuzzy=False):
    """
    Return whether the string can be interpreted as a date.

    :param string: str, string to check for date
    :param fuzzy: bool, ignore unknown tokens in string if True
    """

    try:
        parse(string, fuzzy=fuzzy)
        return True

    except ValueError:
        return False


def dedupe_list(duplicate_list):
    """
    Description: Removes all duplicates from a list.
    """

    return list(OrderedDict.fromkeys(duplicate_list))


def split_data(data, num_splits):
    """
    Description: Splits data for parallel processing.
    Requires numpy. Returns a list of arrays.
    """

    # Calculate the split locations
    split_locations = np.linspace(0, len(data), num_splits)

    # Rounds up the  split_locations
    split_locations = np.ceil(split_locations)

    # Convert split_locations to int for splitting data
    split_locations = split_locations.astype(int)

    # Split data for parallel processing
    data_split = np.split(data, split_locations)

    return data_split


def list_diff(list_1, list_2):
    """
    Description: One liner for finding differences between lists.
    """

    return [i for i in list_1 + list_2 if i not in list_1 or i not in list_2]


def list_common(list_1, list_2):
    """
    Description: One liner for finding commonalities between lists.
    """

    return list(set(list_1).intersection(list_2))


def format_columns(df):
    """
    Description: This function aims to format all columns in a given dataset.
                 It removes special characters, replaces spaces with _, \
                 and converts to lowercase.
    Parameters: df, the DataFrame to format.
    """

    df.columns = [
        re.sub("[^A-Za-z0-9 _.]+", "", c.strip()).replace(" ", "_").lower() for c in df.columns
    ]
    return df
