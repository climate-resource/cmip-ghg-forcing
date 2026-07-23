# Welcome to GHG forcing for CMIP

This project's goal is to produce an output of processed satellite observations from OBS4MIPs data for CH4 and CO2, and explore different approaches to do this. This processing has the goal of making the satellite data consistent with ground based data, so that the output of this pipeline can be used as input for generation of CH4 and CO2 concentrations as input for CMIP experiments, essentially trating it as ground data with satellite data coverage. 

To achieve this, we perform a fit between satellite and ground based data. To determine the best fit, we perform a series of fits from linear to simple random forest regressor, and evaluate them in a consistent way. We then apply the resulting scaling factor, or apply the more complex function of latitude, seasonality, and magnitude, to the satellite data to create the final output. 

## Status

Work in Progress.

Able to:

* download data
* visualize the input data
* process data by collocating ground and satellite observation, scale, and clean it before saving it to a data folder
* visualize the processed data
* perform fits from linear to a simple forest regressor
* generate a latex report with all plots and fit performance indicators
* scale the satellite data with each fit and save the result, with plots of the diff to the original

Not able to:
* choose collocation binning (we could compare a station with an average of closest N gridpoints of satellite)
* perform more complex fits


### Download data

To download all data:

```
make download CONFIG=config_ch4.yaml # and _co2.yaml for co2
```

Since these are external API, check that download was successuful. Expecially for the ecmwf, if something goes wrong, check out documentation linked in the download.py script.

Data will be downloaded to the gitignored /data folder, unzipped, and the zip files will be removed.

Data should not be uploaded to git.


### Visualize input data

To produce a series of useful plots of the ground based and OBS4MIPs satellite data:

```
make visualize CONFIG=config_{gas}.yaml
```

Plots should be saved in the gitignored folder /results/plots. 

Plots should not be uploaded to git. 


### Process data
The most important step for processing is the collocation of satellite and ground based data, which means selecting pairs of values in both datasets that share the same time, location (nearest neighbours), and have valid values. 

On top of this, the data is also cleaned, with every dataset having slightly different requirements. Each dataset is scaled depending on the unit so they are all comparable, in mol/mol. 

The processed data is saved to the gitignored folder /data/paired and plotted, with plots saved in a /results/plots subfolder. 

To run the processing:

```
make collocate CONFIG=config_{gas}.yaml
```

### Perform fits

Different fits can be performed at the same time, and their performance evaluated in a consistent manner. To perform all, run: 

```
make fit CONFIG=config_{gas}.yaml
```

Or run a single fit file independently. 

When adding a new fit, make sure to use paired data. 


### Scale the output data

For each fit configured for a gas, refit on all available paired data and apply it to
the full OBS4MIPs satellite grid, producing a scaled data product with the fit's
parameters recorded in its metadata. Also plots the diff between the scaled and
original satellite data.

```
make scale CONFIG=config_{gas}.yaml
```

This step is off by default in `make endtoend`; pass `SCALE=true` to include it:

```
make endtoend CONFIG=config_{gas}.yaml SCALE=true
```

### Generate the report

Useful for debugging and exploration, a LateX report can be generated with all plots and fit performance tables by running: 

```
make report CONFIG=config_{gas}.yaml
```

Any missing plots will be simply appearing as empty fileds. 

### End-to-end

To perform every single step, from downloading the data to creating the report and producing the final scaled output datasets, run:

```
make endtoend CONFIG=config_{gas}.yaml SCALE=true
```

SCALE is set to false by default, since one might want to only scale accorging to the best fit. 


## Installation

We do all our environment management using [pixi](https://pixi.sh/latest).
To get started, you will need to make sure that pixi is installed
([instructions here](https://pixi.sh/latest),
we found that using the pixi provided script was best on a Mac).

To create the virtual environment, run

```sh
pixi install
pixi run pre-commit install
```

These steps are also captured in the `Makefile` so if you want a single
command, you can instead simply run `make virtual-enviroment`.

Having installed your virtual environment, you can now run commands in your
virtual environment using

```sh
pixi run <command>
```

For example, to run Python within the virtual environment, run

```sh
pixi run python
```

As another example, to run a notebook server, run

```sh
pixi run jupyter lab
```



### Contributing

This shouldn't happen at the moment but you never know.


### Repository structure

The repository is very basic. It imposes no structure on you so you can layout
your Python files, notebooks etc. in any way you wish. We do have a basic
`Makefile` which captures key commands in one place (for more thoughts on why
this makes sense, see
[general principles: automation](https://gitlab.com/znicholls/mullet-rse/-/blob/main/book/general-principles/automation.md)).
For an introduction to `make`, see
[this introduction from Software Carpentry](https://swcarpentry.github.io/make-novice/).
Having said this, if you're not interested in `make`, you can just copy the
commands out of the `Makefile` by hand and you will be 90% as happy for a
simple repository like this.

### Tools

In this repository, we use the following tools:

- git for version-control (for more on version control, see
  [general principles: version control](https://gitlab.com/znicholls/mullet-rse/-/blob/main/book/theory/version-control.md))
    - for these purposes, git is a great version-control system so we don't
      complicate things any further. For an introduction to Git, see
      [this introduction from Software Carpentry](http://swcarpentry.github.io/git-novice/).
- [Pixi](https://pixi.sh/latest/) for environment management
  (for more on environment management, see
  [general principles: environment management](https://gitlab.com/znicholls/mullet-rse/-/blob/main/book/theory/environment-management.md))
    - there are lots of environment management systems.
      Pixi works well in our experience and,
      for projects that need conda,
      it is the only solution we have tried that worked really well.
    - we track the `pixi.lock` file so that the environment
      is completely reproducible on other machines or by other people
      (e.g. if you want a colleague to take a look at what you've done)
- [pre-commit](https://pre-commit.com/) with some very basic settings to get some
  easy wins in terms of maintenance, specifically:
    - code formatting with [ruff](https://docs.astral.sh/ruff/formatter/)
    - basic file checks (removing unneeded whitespace, not committing large
      files etc.)
    - (for more thoughts on the usefulness of pre-commit, see
      [general principles: automation](https://gitlab.com/znicholls/mullet-rse/-/blob/main/book/general-principles/automation.md)
    - track your notebooks using
    [jupytext](https://jupytext.readthedocs.io/en/latest/index.html)
    (for more thoughts on the usefulness of Jupytext, see
    [tips and tricks: Jupytext](https://gitlab.com/znicholls/mullet-rse/-/blob/main/book/tips-and-tricks/managing-notebooks-jupytext.md))
        - this avoids nasty merge conflicts and incomprehensible diffs

## Original template

This project was generated from this template:
[basic python repository](https://gitlab.com/openscm/copier-basic-python-repository).
[copier](https://copier.readthedocs.io/en/stable/) is used to manage and
distribute this template.
