# Consent Callback Simulator

Explore how callback reach affects what human navigators learn after an AI consent call ends early. The simulator generates 100 synthetic participants, interrupts 20 calls, and compares the simulated causes with the reasons navigators confirm.

## Run the dashboard

From the project directory in Windows PowerShell, run these commands. Skip the first command if you already have a virtual environment named `.venv`.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt streamlit
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The installation command adds Streamlit alongside the simulation dependencies in `requirements.txt`. Open the local URL printed in the terminal. Press Ctrl+C to stop the server.

## Try a scenario

Start with the defaults, then raise **Callback reach for human preference** to 80%. Compare the confirmed counts and **Unknown %** in the Overall tab. The underlying causes stay the same while the navigator learns more about participants who preferred a person.

| Sidebar control | Default | What it changes |
| --- | ---: | --- |
| Interruptions due to signal loss | 50% | Sets the exact share caused by signal loss. Each 5 percentage points represents one call. The remaining participants preferred a human. |
| Callback reach for signal loss | 80% | Sets the probability of reaching each participant whose call lost signal. |
| Callback reach for human preference | 20% | Sets the probability of reaching each participant who preferred a human. |

Reach is a probability, so the observed percentage can differ from the slider value. Fixed random seeds make it easier to compare settings across runs.

## Read the results

The **Overall**, **Age band**, **Race**, and **Ethnicity** tabs show the same measures for different groups.

- **Participants** counts everyone in the row. **Interruptions** counts calls that ended early.
- **Actual** counts show the causes assigned by the simulation.
- **Confirmed** counts show what navigators learned from successful callbacks. The model assumes everyone reached discloses the assigned cause.
- **Unknown** counts unsuccessful callbacks. **Unknown %** divides that count by the row's interruptions. For example, 3 unknowns among 5 interruptions gives 60%. The rate is blank when there are no interruptions.

The suggested next step uses confirmed and unknown counts. A cause must account for more than half of all interruptions to trigger a cause-specific recommendation. With 10 confirmed signal losses and 10 unknowns, the dashboard suggests improving follow-up.

## Run individual steps

Use the same virtual environment to inspect each stage in PowerShell. Each script generates its own inputs.

```powershell
.\.venv\Scripts\python.exe cohort.py
.\.venv\Scripts\python.exe interruptions_reasons.py --signal-loss-percent 50
.\.venv\Scripts\python.exe callback_simulation.py --signal-loss-percent 50 --signal-loss-reach 0.8 --human-preference-reach 0.2
```

The command line accepts signal loss percentages from 0 to 100 in steps of 5. Both reach arguments use probabilities from 0 to 1. The callback output groups simulated causes by row and navigator findings by column.

## Model assumptions

The simulator samples demographics and trust scores independently and selects 20 distinct participants at random for interruptions. Lower trust increases the chance of being assigned a preference for a human. This relationship is a modeling assumption. Differences across demographic groups in this small synthetic cohort do not establish patterns in real populations.

<!-- Keep the simulation steps in execution order when documenting the workflow.
     cohort.py -> interruptions_reasons.py -> callback_simulation.py
     app.py runs all three steps and displays the results. -->
