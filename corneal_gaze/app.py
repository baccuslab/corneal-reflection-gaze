"""Main window and command-line entry point."""

import sys


def create_window():
    # Imported here so that tracking worker processes do not load the GUI.
    from PyQt5.QtWidgets import QMainWindow, QTabWidget

    from .centroids_tab import CentroidsTab
    from .gaze_tab import GazeTab
    from .geometry_tab import GeometryTab

    window = QMainWindow()
    window.setWindowTitle("Corneal reflection gaze estimation")
    window.resize(1200, 950)
    tabs = QTabWidget(window)
    window.setCentralWidget(tabs)
    window.centroids_tab = CentroidsTab()
    window.geometry_tab = GeometryTab()
    window.gaze_tab = GazeTab()
    tabs.addTab(window.centroids_tab, "1. Centroids")
    tabs.addTab(window.geometry_tab, "2. Geometry")
    tabs.addTab(window.gaze_tab, "3. Gaze Estimation")
    window.tabs = tabs
    return window


def main():
    from PyQt5.QtWidgets import QApplication

    app = QApplication(sys.argv)
    window = create_window()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
