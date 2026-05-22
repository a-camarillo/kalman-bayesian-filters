{
  description = "A very basic flake";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs?ref=nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };

      python = pkgs.python3.withPackages (ps: with ps; [
          ps.numpy
          ps.scipy
          ps.matplotlib
          ps.control
          ps.jupyter
          ps.filterpy
          ]
        );

      pyLSP = pkgs.ty;
    in
    {
    devShells.${system}.default = pkgs.mkShell {
      packages = [
        pkgs.quartoMinimal
        python
        pyLSP
      ];
      shellHook = ''
        PS1='nix shell$ '
      '';
    };
  };
}
