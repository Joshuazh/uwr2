"""
Python utility functions for class introspection.

This module provides helper functions for working with class hierarchies,
particularly for finding all subclasses of a given class.
"""

def all_subclasses(cls):
    """
    Recursively find all subclasses of a given class.
    
    This function returns a set containing all subclasses of the input class,
    including subclasses of subclasses (recursive).
    
    Args:
        cls: The class to find subclasses for
        
    Returns:
        set: A set containing all subclasses of the input class
    """
    return set(cls.__subclasses__()).union(
        [s for c in cls.__subclasses__() for s in all_subclasses(c)]
    )


def all_subclasses_leaf(cls):
    """
    Find all leaf subclasses of a given class.
    
    A leaf subclass is a class that has no further subclasses.
    
    Args:
        cls: The class to find leaf subclasses for
        
    Returns:
        list: A list containing a filter object for leaf classes and all subclasses
        
    Note:
        This function may have an implementation issue as it returns a filter object
        without applying it to a sequence.
    """
    classes = all_subclasses(cls)
    return list(filter(lambda item: len(item.__subclasses__()) == 0, classes))


