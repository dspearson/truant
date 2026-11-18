// A managed (.NET) program: the source of managed_hello.dll, which the tests feed to the
// rewrite as an example of a PE file that holds bytecode and no machine code.
//
// Compiled with the C# compiler of the .NET SDK 10.0, without a project file:
//   dotnet <sdk>/Roslyn/bincore/csc.dll -out:managed_hello.dll \
//     -r:<runtime>/System.Runtime.dll -r:<runtime>/System.Console.dll \
//     -r:<runtime>/System.Private.CoreLib.dll managed_hello.cs
// and run with `dotnet exec --runtimeconfig <a runtime configuration> managed_hello.dll`.
using System;
static class P
{
    static int Work(int n)
    {
        int s = 0;
        for (int i = 0; i < n; i++)
        {
            switch (i % 5)
            {
                case 0: s += i; break;
                case 1: s ^= 3; break;
                case 2: s -= i * 2; break;
                default: s = s * 3 + 1; break;
            }
        }
        return s;
    }
    static int Main(string[] args)
    {
        Console.WriteLine("managed " + Work(40 + args.Length));
        return 0;
    }
}
