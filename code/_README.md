# Dev process notes

# Server runs

Laptop:

```sh
minority-reports-defense $ ./bin/putcode.sh
```

Server:

```sh
code $ screen

code $ ./bin/docker_build
code $ ./bin/docker_run

```


# Testing

We use pytest as a bit more capable.

% python -m pytest defend --doctest-modules --typeguard-packages=defend
