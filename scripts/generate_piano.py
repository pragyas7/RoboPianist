"""Generate 88-key MuJoCo piano XML (vertical slide keys or back-pivoted hinged keys).

Usage:
    python scripts/generate_piano.py                # default assets/piano.xml (slide)
    python scripts/generate_piano.py --hinged       # assets/piano_hinged.xml (hinged levers)
"""

import argparse


SLIDE_HEADER = """
<mujoco model="piano_88">
  <default>
    <!-- contype 2, conaffinity 0: keys collide with fingertips, not with each other. -->
    <geom rgba="0.9 0.9 0.9 1" type="box" contype="2" conaffinity="0"
          friction="0.8 0.005 0.0001" solref="0.02 1" solimp="0.9 0.95 0.001"/>
    <!-- Keys are slide joints with spring return (counterweighted in HandPlayer under gravity). -->
    <joint type="slide" axis="0 0 -1" limited="true" range="0 0.012" damping="2.0" stiffness="200" armature="0.001" solreflimit="0.002 1" solimplimit="0.99 0.999 0.0001"/>
  </default>
  <worldbody>
"""

HINGE_HEADER = """
<mujoco model="piano_88_hinged">
  <default>
    <geom rgba="0.9 0.9 0.9 1" type="box" contype="2" conaffinity="0"
          friction="0.8 0.005 0.0001" solref="0.02 1" solimp="0.9 0.95 0.001"/>
    <!-- Realistic back-pivoted piano key levers (~12mm travel at the front playing edge). -->
    <joint type="hinge" axis="1 0 0" limited="true" damping="0.05" stiffness="4.5" armature="0.0005" solreflimit="0.002 1" solimplimit="0.99 0.999 0.0001"/>
  </default>
  <worldbody>
"""

FOOTER = """
            <!-- Physical CC64 Sustain Pedal (1-DOF spring-loaded damper-lift pedal) -->
            <body name="sustain_pedal_body" pos="0.72 -0.22 -0.18">
                <inertial pos="0 0 0" mass="0.10" diaginertia="0.0005 0.0005 0.0005"/>
                <joint name="sustain_pedal" type="slide" axis="0 0 -1" range="0 1" stiffness="40" damping="3.0" armature="0.01" limited="true"/>
                <geom name="sustain_pedal_geom" type="box" size="0.025 0.065 0.008" rgba="0.82 0.68 0.25 1" contype="0" conaffinity="0"/>
            </body>
  </worldbody>
  <actuator>
    <position name="A_sustain_pedal" joint="sustain_pedal" kp="600" kv="30" ctrlrange="0 1" forcerange="-200 200"/>
  </actuator>
</mujoco>
"""


def generate(hinged: bool = False, outfile: str = "") -> str:
    xml = HINGE_HEADER if hinged else SLIDE_HEADER
    octave_width = 0.164
    is_white = [True, False, True, False, True, True, False, True, False, True, False, True]
    offsets = [0, 0.014, 0.024, 0.041, 0.048, 0.072, 0.083, 0.096, 0.108, 0.120, 0.133, 0.144]
    start_offset = -0.02

    for midi in range(21, 109):
        rel_note = (midi - 21 + 9) % 12
        octave = (midi - 21 + 9) // 12
        base_x = (octave * octave_width) + offsets[rel_note] + start_offset

        if is_white[rel_note]:
            jnt = (
                f'<joint name="k{midi}" pos="0 0.075 0" range="0 0.088"/>'
                if hinged
                else f'<joint name="k{midi}"/>'
            )
            xml += f"""
            <body name="key_{midi}" pos="{base_x} -0.1 0">
                {jnt}
                <geom size="0.011 0.075 0.01" pos="0 0 0"/>
                <site name="s_{midi}" pos="0 -0.06 0.01" size="0.005" rgba="1 0 0 0.5"/>
            </body>"""
        else:
            jnt = (
                f'<joint name="k{midi}" pos="0 0.05 0" range="0 0.130"/>'
                if hinged
                else f'<joint name="k{midi}"/>'
            )
            xml += f"""
            <body name="key_{midi}" pos="{base_x} -0.05 0.02">
                {jnt}
                <geom size="0.006 0.05 0.01" rgba="0.1 0.1 0.1 1"/>
                <site name="s_{midi}" pos="0 -0.04 0.01" size="0.005" rgba="1 0 0 0.5"/>
            </body>"""

    xml += FOOTER
    target = outfile or ("assets/piano_hinged.xml" if hinged else "assets/piano.xml")
    with open(target, "w", encoding="utf-8") as f:
        f.write(xml)
    print(f"Generated {target} ({'hinged' if hinged else 'slide'})")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hinged", action="store_true", help="Generate back-pivoted hinged piano keys")
    parser.add_argument("--outfile", default="", help="Optional output XML path")
    args = parser.parse_args()
    generate(hinged=args.hinged, outfile=args.outfile)
