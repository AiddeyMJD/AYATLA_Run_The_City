# AYATLA: A Multimodal, Context-Aware and Adaptive Hands-Free Gaming System.

## Related work

Wobbrock, Morris, and Wilson studied how users chose gestures for a surface interface [1]. Their elicitation approach raises a design question for hands-free games. Which movements would players associate with an intended response? AYATLA uses lateral leans to represent lane changes and a squat to represent passing beneath an obstacle. These mappings follow the spatial demands of the game. Their usability requires separate evaluation with players.

A camera-based game must locate the player and interpret movement over time. BlazePose estimates 33 body landmarks for a single person [2]. These landmarks make it possible to follow individual body parts across frames. A single frame, however, may show the same wrist position during both the upward and downward phases of a jump. The order of observations helps distinguish these motions.

Johnson and Hogg modeled distributions of tracked object trajectories for event recognition [3]. In AYATLA, an object class alone cannot specify an intended action. For example, a player can move the same bottle in a circle or along a horizontal line. We retain the track identifier to associate observations across frames and classify the geometry of each resulting stroke.

Wobbrock, Wilson, and Li introduced the $1 recognizer for matching two-dimensional strokes against examples using geometric distance [4]. This approach suits a small gesture vocabulary because developers can inspect and replace individual templates. In AYATLA, a sequence of body landmarks or tracked object centers supplies the stroke. Direction carries meaning in this setting. For example, left and right swipes have similar shapes but request different actions. We therefore restrict rotation during matching. A limitation of this representation is that two actions with similar projected paths can be difficult to distinguish when their main difference is depth or speed.

## Methodology

### Skeleton trajectories

The vision process extracts shoulder-normalized coordinates for the nose, shoulder midpoint and both wrists from MediaPipe Pose. The recognizer maintains a rolling history for each landmark and clears it when tracking is lost. The system favors the nose when its path reaches 0.8 shoulder widths and the sample count is sufficient. Otherwise, it considers the more active wrist before falling back to an eligible nose path. It compares eligible trajectories with templates for the corresponding landmark stream. The 35 stored examples represent jumping, squatting, leaning left and leaning right. The system applies a similarity threshold of 0.75 and a cooldown to reduce repeated detections during one movement.

### Object trajectories

An external tracker supplies a persistent identifier, class label and center or bounding box for each detection. The service converts pixel coordinates to normalized image coordinates using frame dimensions and keeps separate histories by identifier. It ends a stroke when motion stops or the track expires. Minimum sample and path-length checks discard short traces. Eight templates cover four swipe directions, clockwise and counterclockwise circles, a check mark and a zigzag. The class label travels with the result, allowing objects of different classes to produce the same action. The object similarity threshold is 0.72.

### Matching and communication

Both pipelines resample each path to 64 equally spaced points, scale it uniformly to fit a 250-unit square and center it. The matcher searches within 15 degrees of the observed orientation in either direction and selects the template with the smallest mean distance between corresponding points. For mean distance d, the score is 1 minus d divided by half the diagonal of the 250-unit square, clipped to [0, 1]. Similarity scores express geometric fit and are not probabilities. Accepted actions travel as newline-delimited JSON over TCP through the local hub. The game retains its existing gesture controls so that a movement cannot trigger a second command through this additional channel.

## Preliminary offline evaluation

We held out each stored skeleton trajectory once and matched it against the remaining examples. The correct class ranked first for 35 of 35 trajectories. Applying the threshold accepted 30 correct classifications (85.7%) and rejected five. The evaluation uses selected recordings and does not establish performance on unseen participants or continuous video. Ten simulated object cases with added noise, translation and scaling yielded ten expected labels. These cases check the recognition pipeline only. A live evaluation should report missed actions, false activations during inactivity and response delay separately for each participant and input type.

## References

[1] J. O. Wobbrock, M. R. Morris, and A. D. Wilson, “User-defined gestures for surface computing,” in Proc. ACM CHI, 2009, pp. 1083–1092, doi: 10.1145/1518701.1518866.

[2] V. Bazarevsky et al., “BlazePose: On-device Real-time Body Pose tracking,” arXiv:2006.10204, 2020. https://arxiv.org/abs/2006.10204

[3] N. Johnson and D. C. Hogg, “Learning the distribution of object trajectories for event recognition,” in Proc. British Machine Vision Conf., 1995, pp. 58.1–58.10, doi: 10.5244/C.9.58.

[4] J.O. Wobbrock, A. D. Wilson, and Y. Li, “Gestures without libraries, toolkits or training: A $1 recognizer for user interface prototypes,” Proc. ACM UIST, 2007, pp. 159–168. https://doi.org/10.1145/1294211.1294238