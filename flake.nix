{
outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in {
      devShells.${system}.default = pkgs.mkShell {
        buildInputs = [
          pkgs.python3
          pkgs.python3Packages.numpy
          pkgs.python3Packages.pandas
          pkgs.uv
          pkgs.stdenv.cc.cc.lib # Provides libstdc++.so.6
        ];

        shellHook = ''
          # 1. Point to the NixOS hardware driver (this is key!)
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${pkgs.stdenv.cc.cc.lib}/lib:$LD_LIBRARY_PATH"
          
          # 2. Setup a standard venv
          python -m venv .venv
          source .venv/bin/activate
          
          echo "Ready! You can now run: pip install torch torchvision"
        '';
      };
    };
}
