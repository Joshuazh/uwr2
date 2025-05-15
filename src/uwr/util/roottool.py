import lazy_loader
import numpy as np
from array import array

import numpy as np
from array import array


class roottool(object):
    id_th2d = 0
    id_th1d = 0
    name = "roottool_auto_generated"

    @classmethod
    def hist2th2d(cls, h2d, edge_x, edge_y, h2d_err=None):
        """
        x,y
        """
        cls.id_th2d += 1
        id_th2d = cls.id_th2d

        h2d = np.concatenate(
            [np.zeros(shape=(h2d.shape[0], 1)), h2d, np.zeros(shape=(h2d.shape[0], 1))],
            axis=1,
        )
        h2d = np.concatenate(
            [np.zeros(shape=(1, h2d.shape[1])), h2d, np.zeros(shape=(1, h2d.shape[1]))],
            axis=0,
        )
        h2d = array("d", h2d.reshape(-1))

        try:
            import ROOT 
        except ImportError:
            raise RuntimeError(
                "ROOT is required for this functionality but not found. "
                "Please install ROOT with: pip install ROOT "
                "(or follow installation instructions in pyproject.toml)"
            )
            
        h2 = ROOT.TH2D(
            f"h2_{cls.name}_{id_th2d}",
            f"{cls.name}_{id_th2d}",
            len(edge_x) - 1,
            array("d", edge_x),
            len(edge_y) - 1,
            array("d", edge_y),
        )
        h2.SetContent(h2d)
        if h2d_err is not None:
            h2d_err = np.concatenate(
                [
                    np.zeros(shape=(h2d_err.shape[0], 1)),
                    h2d_err,
                    np.zeros(shape=(h2d_err.shape[0], 1)),
                ],
                axis=1,
            )
            h2d_err = np.concatenate(
                [
                    np.zeros(shape=(1, h2d_err.shape[1])),
                    h2d_err,
                    np.zeros(shape=(1, h2d_err.shape[1])),
                ],
                axis=0,
            )
            h2d_err = array("d", h2d_err.reshape(-1))
            h2.SetErrors(array("d", h2d_err))

        return h2

    @classmethod
    def hist2th1d(cls, h1d, edge_x, h1d_err=None):
        """
        x,y
        """
        cls.id_th1d += 1
        id_th1d = cls.id_th1d

        h1d = np.concatenate([np.array([0]), h1d, np.array([0])], axis=1)

        try:
            import ROOT 
        except ImportError:
            raise RuntimeError(
                "ROOT is required for this functionality but not found. "
                "Please install ROOT with: pip install ROOT "
                "(or follow installation instructions in pyproject.toml)"
            )
            
        h1 = ROOT.TH2D(
            f"h1_{cls.name}_{id_th1d}",
            f"{cls.name}_{id_th1d}",
            len(edge_x) - 1,
            array("d", edge_x),
        )
        h1.SetContent(h1d)
        if h1d_err is not None:
            h1d_err = np.concatenate([np.array([0]), h1d_err, np.array([0])], axis=1)
            h1d_err = array("d", h1d_err)
            h1.SetErrors(array("d", h1d_err))

        return h1


hist2th2d = roottool.hist2th2d
hist2th1d = roottool.hist2th1d
