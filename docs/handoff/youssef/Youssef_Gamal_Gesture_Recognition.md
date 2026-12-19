# Gesture recognition in AYATLA
Youssef Gamal | 248753 | Phase IV

## Related work

A camera-based game must locate the player and interpret movement over time. BlazePose estimates 33 body landmarks for a single person [1]. These landmarks make it possible to follow individual body parts across frames. A single frame, however, may show the same wrist position during both the upward and downward phases of a jump. The order of observations helps distinguish these motions.

Wobbrock, Wilson, and Li introduced the $1 recognizer for matching two-dimensional strokes against examples using geometric distance [2]. This approach suits a small gesture vocabulary because developers can inspect and replace individual templates. In AYATLA, a sequence of body landmarks or tracked object centers supplies the stroke. Direction carries meaning in this setting. For example, left and right swipes have similar shapes but request different actions. We therefore restrict rotation during matching. A limitation of this representation is that two actions with similar projected paths can be difficult to distinguish when their main difference is depth or speed.

## Methodology

### Skeleton trajectories

The vision process extracts shoulder-normalized coordinates for the nose, shoulder midpoint and both wrists from MediaPipe Pose. The recognizer maintains a rolling history for each landmark and clears it when tracking is lost. It compares eligible trajectories with templates for the corresponding landmark stream. The 35 stored examples represent jumping, squatting, leaning left and leaning right. The system applies a similarity threshold of 0.75 and a cooldown to reduce repeated detections during one movement.

### Object trajectories

An external tracker supplies a persistent identifier, class label and center or bounding box for each detection. The service converts pixel coordinates to normalized image coordinates using frame dimensions and keeps separate histories by identifier. It ends a stroke when motion stops or the track expires. Minimum sample and path-length checks discard short traces. Eight templates cover four swipe directions, clockwise and counterclockwise circles, a check mark and a zigzag. The class label travels with the result, allowing objects of different classes to produce the same action. The object similarity threshold is 0.72.

### Matching and communication

Both pipelines resample each path to 64 equally spaced points, scale it uniformly to fit a 250-unit square and center it. The matcher searches within 15 degrees of the observed orientation in either direction and selects the template with the smallest mean distance between corresponding points. Similarity scores express geometric fit and are not probabilities. Accepted actions travel as newline-delimited JSON over TCP through the local hub. The game retains its existing gesture controls so that a movement cannot trigger a second command through this additional channel.

## Preliminary offline evaluation

We held out each stored skeleton trajectory once and matched it against the remaining examples. The correct class ranked first for 35 of 35 trajectories. Applying the threshold accepted 30 correct classifications (85.7%) and rejected five. The evaluation uses selected recordings and does not establish performance on unseen participants or continuous video. Ten simulated object cases with added noise, translation and scaling yielded ten expected labels. These cases check the recognition pipeline only. A live evaluation should report missed actions, false activations during inactivity and response delay separately for each participant and input type.

## References

[1] V. Bazarevsky et al., “BlazePose: On-device Real-time Body Pose tracking,” arXiv:2006.10204, 2020. https://arxiv.org/abs/2006.10204

[2] J. O. Wobbrock, A. D. Wilson, and Y. Li, “Gestures without libraries, toolkits or training: A $1 recognizer for user interface prototypes,” Proc. ACM UIST, 2007, pp. 159–168. https://doi.org/10.1145/1294211.1294238
