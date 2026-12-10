namespace GraphRag.Benchmark
{
    internal class Program
    {
        static void Main(string[] args)
        {
            BenchmarkRunner benchmarkRunner = new BenchmarkRunner();
            benchmarkRunner.RunWithRecallAtK(k: 10);
        }
    }
}
