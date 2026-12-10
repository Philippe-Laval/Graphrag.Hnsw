namespace GraphRag.Benchmark
{
    internal class Program
    {
        static void Main(string[] args)
        {
            BenchmarksRunner benchmarkRunner = new BenchmarksRunner();
            benchmarkRunner.RunWithRecallAtK(k: 10);
        }
    }
}
