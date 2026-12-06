"""Exact Hamming-radius lookup for perceptual hashes, without a linear scan."""


class HashIndex:
    def __init__(self, radius=4):
        self.radius = radius
        self.root = None

    def contains(self, value):
        pending = [self.root] if self.root else []
        while pending:
            current, children = pending.pop()
            distance = (value ^ current).bit_count()
            if distance <= self.radius:
                return True
            pending.extend(child for edge, child in children.items()
                           if distance - self.radius <= edge <= distance + self.radius)
        return False

    def add(self, value):
        if self.root is None:
            self.root = (value, {})
            return
        node = self.root
        while True:
            current, children = node
            distance = (value ^ current).bit_count()
            if not distance:
                return
            if distance not in children:
                children[distance] = (value, {})
                return
            node = children[distance]
