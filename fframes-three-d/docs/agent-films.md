# Films by agents, with fframes alone

The goal: an agent gets a story and makes a film of it with fframes, from the set to the finished
file. It sees its own mistakes and corrects them. A person decides about the story, the look and the
voices.

## Rules

- One program. Libraries are fine when their license allows it. Their notices are in
  `THIRD_PARTY.md`.
- Each step begins with tests that state what is true: a volume, a distance, a time. Pictures are
  compared between all four renderers, and looked at.
- What an agent needs to know comes as text, in one line for each thing, with the place and the
  way out. A picture is for taste, and text is for mistakes.
- The same input gives the same film, on each computer.
- A step is done when its tests pass, the skill explains it, and the test film uses it.

## Steps

| | What | Done when |
| --- | --- | --- |
| 1 ✓ | **Solids.** Join, cut and overlap closed shapes. Each surface keeps its material | Volumes are exact, and all materials survive |
| 2 ✓ | **Checks.** What is open, loose, floating or almost touches, as text | It finds the mistakes that are planted in a set |
| 3 ✓ | **Shapes.** Round edges, chamfers, hollow bodies, borders | Sizes are exact, and the results are closed |
| 4 ✓ | **Falling.** Things fall, hit, stack and roll | Energy, rest and repeatability |
| 5 ✓ | **Looks.** A set turns into a drawing in one call. Wood, stone and cloth by name. Japanese text on signs and books | The four renderers agree |
| 6 ✓ | **Staging.** Actors walk to marks, turn to each other, sit, hold things. Shots by their names: wide, two people, close | No foot slides, no face is cut off |
| 7 ✓ | **Talking.** Lines with their sound become mouths, looks, nods, pauses, cuts and subtitles | Mouths are within a frame of the sound |
| 8 ✓ | **Review.** One command reports on the whole film: faces that are hidden or out of the picture, things in each other, sound that is cut off, still frames | It finds planted mistakes, and a good film passes |
| 9 ✓ | **Guide.** The skill leads from a story to a film, and another agent makes one with it alone | The film of that agent passes the review |

## After that

| | What | Done when |
| --- | --- | --- |
| 10 ✓ | **Ground.** Slopes, stairs and hills of the set | A foot for each tread, none in the ground, no jump of the body |
| 11 ✓ | **Hands.** Thumbs, both hands, giving things, knees that bend | The thing is between the palms and never jumps |
| 12 ✓ | **Together.** Hugs, handshakes, hand in hand, dances on the beat | Hands meet, bodies do not |
| 13 ✓ | **Sharper review.** Hands in bodies, people in the air, cuts that jump, long shots, bad light | It finds planted mistakes |
| 14 ✓ | **Voices.** An engine on the same computer speaks the lines | Made once, and the same each time |
| 15 ✓ | **More moves.** Running, lying down, stage fights, dances count by count | Feet hold while they are down, poses are there on the beat, nobody is touched |
| 16 ✓ | **Music and small sounds.** Four tunes, steps, claps and hits | In tune, on the beat, and softer under voices |
| 17 ✓ | **The whole body.** Crawling, ladders, swimming, lying on each side; hair and bags on a bed | Hands, knees and feet hold where they are down, nothing jumps, hair stays above the bed |
| 18 ✓ | **Composed music.** Seven moods with a form, chords that lead on, and variations | Melodies fit their chords and bars, an even level, an ending |
| 19 ✓ | **Through the air and up.** Jumps, leaps, dives, climbing on trees and rocks; long things on a back lie on the ground | Bodies fall as things do, hands and toes are on the surface, nobody hits the ground of the lake |
| 20 ✓ | **Tricks, and climbs without limits.** Rolls, cartwheels, handstands, somersaults; ledges, trunks that go on, low rooms; stiff wings and swords | Hands and feet hold, bodies fall, the head never touches the floor, nothing is inside of the rock |
| 21 ✓ | **Twists, bars, two together.** Turns around the long axis, pull-ups, swings, a hip circle; leapfrog and piggyback | Hands are at the bar while the feet are free, nobody goes through anybody |
| 22 ✓ | **Two turns, giants, lifts, bags.** Double twists and backflips, all around a high bar; lifted, swung around, thrown and caught; bags put down and taken up; ledges as fast as walls | Hands hold or the body falls, a bag never jumps or doubles, what is taken off touches nobody |
| 23 ✓ | **Rings, a beam, throws, pyramids.** A cross and an L on rings, a cartwheel on a beam, from one to another, six people on each other; hair goes around who is near | Hands have the rings, feet are on the beam, someone flies free and is caught, knees are on backs, nobody hits a low ceiling unseen |
| 24 ✓ | **Nobody in the way.** People walk around each other; swings on rings, somersaults on a beam and out of a throw, standing on shoulders | Nobody comes nearer than 0.36 m on the way, feet are on the line of the beam and on the shoulders, who is thrown turns over and lands on both feet |
| 25 ✓ | **In any order, and higher.** Ways bend around who comes later in the script; a handstand and giants on rings, a somersault into the hands of someone else, a tower of three | Who was written first does not walk into who came later, feet are on shoulders and hands at ankles on both levels, a caught one never touches the other two with head or feet |

The test film is one scene in a tea room with two people, tea and a wave goodbye. It grows with each
step.

## What comes from outside

Characters and motions with their licenses, and a speech engine such as AivisSpeech or VOICEVOX, or sound
files.
