class Step():
    def __init__(self, dataset):
        self.dataset = dataset

    def __str__(self):
        return self.__class__.__name__
    
    def run(self):
        raise NotImplementedError("Run method not implemented")
    
    def validate(self):
        raise NotImplementedError("Validate method not implemented")