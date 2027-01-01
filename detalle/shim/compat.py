# nombres que cambiaron en numpy desde que se escribieron estos programas
import numpy as np
np.VisibleDeprecationWarning=np.exceptions.VisibleDeprecationWarning
for a,b in (("float",float),("int",int),("bool",bool),("object",object)):
    if a not in np.__dict__: setattr(np,a,b)
