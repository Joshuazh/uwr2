
def all_subclasses(cls):
    return set(cls.__subclasses__()).union(
    [s for c in cls.__subclasses__() for s in all_subclasses(c)])

def all_subclasses_leaf(cls):
    classes=all_subclasses(cls)
    return [filter(lambda item:len(item.__subclasses__())==0),classes]
    