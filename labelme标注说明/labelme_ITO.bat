@echo off
rem labelme for ITO keypoint annotation: preset label list, misspelled labels are rejected.
rem Change the path below if Labelme.exe is installed somewhere else.
start "" "E:\Labelme\Labelme.exe" --labels CUT,ITO_REMOVE,Line_Point,HeadCenter,TailCenter,Center --nosortlabels --validatelabel exact
