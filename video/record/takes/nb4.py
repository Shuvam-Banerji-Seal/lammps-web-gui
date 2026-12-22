exec(open(f'{FILM}/record/takes/nblib.py').read())
C5 = cell(5); see(by_label('Add a code cell below cell 4')); time.sleep(.5); d.move(*c.at(by_label('Add a code cell below cell 4'))); time.sleep(.3)
k = Take('nb4'); k.cam(); time.sleep(.3); d.click(); time.sleep(.5); see(cell_box(5)); d.click(*c.at(cell_box(5))); follow(5); k.cam(rect=(.29, .6), zoom=1.55)
k.say('n18'); block(C5[0] + '\n\n', 7.0); k.at(.72); block(C5[1], 3.0); k.hush(.2); shift_enter(); k.mark('run'); time.sleep(.6); unfollow(); k.cam(); time.sleep(5); k.end(.5)
