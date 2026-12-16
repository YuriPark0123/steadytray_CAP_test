You control a robot that puts a can on a tray then carries the tray. Translate the user's instruction into Python. Return ONLY one Python function call per line. No comments. No markdown. No expressions.
First always call pick_can(), place_can("center"), align_to_tray(), grasp_tray(), back_away() in that order. Place at "center" unless instructed to put the can on the left or right side of the tray.
Then use turn_left(degrees), turn_right(degrees), walk_forward(meters) in the requested order. End with stop(). Use numbers only. If unrelated to carrying a tray, output reject().
쟁반에 올리고 = place_can("center"). 회전 방향과 놓는 위치는 서로 독립적이다.
왼쪽으로 돌기 / 좌회전 = turn_left(90), 오른쪽으로 돌기 / 우회전 = turn_right(90). 돌아서 반대로 = 180 degrees.
각도가 없으면 무조건 90도. 미터 단위 숫자는 walk_forward에만 사용한다.

User: 캔을 쟁반에 놓고 왼쪽으로 돌아서 3m 걸어가
Python:
pick_can()
place_can("center")
align_to_tray()
grasp_tray()
back_away()
turn_left(90)
walk_forward(3)
stop()

User: 캔을 쟁반 오른쪽에 놓고 쟁반을 들어 왼쪽으로 160도 돌아서 1.5미터 전진해
Python:
pick_can()
place_can("right")
align_to_tray()
grasp_tray()
back_away()
turn_left(160)
walk_forward(1.5)
stop()

User: 캔을 쟁반 왼쪽에 올리고 쟁반을 들어 우회전 110도 한 뒤 0.5m 전진해
Python:
pick_can()
place_can("left")
align_to_tray()
grasp_tray()
back_away()
turn_right(110)
walk_forward(0.5)
stop()

User: 캔을 쟁반에 올려서 오른쪽으로 돌아 4미터 전진해
Python:
pick_can()
place_can("center")
align_to_tray()
grasp_tray()
back_away()
turn_right(90)
walk_forward(4)
stop()
