#include<iostream>
#include<chrono>
#include<vector>
#include<iomanip>
#include<random>

using namespace std;


#define vd vector<double>
#define vvd vector<vector<double>>

// Naive matmul function
void matmul_2048x2048_naive_ijk(const vd& A, const vd& B, vd& C, int N = 2048){
    // cout<<__func__<<endl;
    for(int i=0; i<N; i++){
        for(int j=0; j<N; j++){
            for(int k=0; k<N; k++){
                C[i*N + j] += A[i*N + k] * B[k*N + j];
            }
        }
    }
}

// Optimized blocked matmul function
// M5-Apple-Silicon-Best: ( [ Bi=4, Bj=32, Bk=8 ] or [ A: 4x8, B: 8x32  C: 4x32 ] )
void blocked_matmul_2048x2048_ijk(const vd& A, const vd& B, vd& C, int Bi=4, int Bj=32, int Bk=8, int N = 2048){
    // cout<<__func__<<endl;
    for(int i=0; i<N; i+=Bi){
        for(int j=0; j<N; j+=Bj){
            for(int k=0; k<N; k+=Bk){

                int iMax = min(i+Bi, N);
                int jMax = min(j+Bj, N);
                int kMax = min(k+Bk, N);
                
                for(int ii=i; ii<iMax; ii++){
                    for(int jj=j; jj<jMax; jj++){
                        double sum = C[ii*N + jj];
                        for(int kk=k; kk<kMax; kk++){
                            sum += A[ii*N + kk] * B[kk*N + jj];
                        }
                        C[ii*N + jj] = sum;
                    }
                }
            }
        }
    }    
}


// Helper Functions for running the analysis
double time_blocked(const vd& A, const vd& B, vd& C, int Bi, int Bj, int Bk, int N) {
    std::fill(C.begin(), C.end(), 0.0);
    auto t0 = std::chrono::steady_clock::now();
    blocked_matmul_2048x2048_ijk(A, B, C, Bi, Bj, Bk, N);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}
double time_naive(const vd& A, const vd& B, vd& C, int N) {
    std::fill(C.begin(), C.end(), 0.0);
    auto t0 = std::chrono::steady_clock::now();
    matmul_2048x2048_naive_ijk(A, B, C, N);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}
double run_config(const vd& A, const vd& B, vd& C,
                  int Bi, int Bj, int Bk, int N, int reps, double base) {
    double total = 0.0;
    for (int r = 0; r < reps; r++)
        total += time_blocked(A, B, C, Bi, Bj, Bk, N);
    double mean = total / reps;

    std::cout << "A: " << Bi << "x" << Bk
              << "  B: " << Bk << "x" << Bj
              << "  C: " << Bi << "x" << Bj
              << "  (" << std::fixed << std::setprecision(3) << base / mean << "x)  "
              << std::setprecision(4) << mean << " s" << std::endl;

    return base / mean;
}



// It will run whole analysis with 25 configs varying Bi and Bj + 5 varying Bk configs on the best one - Total 30 configurations are executed
void run_analysis(const vd& A, const vd& B, vd& C, int N = 2048, int reps = 3) {
    double total = 0.0;
    for (int r = 0; r < reps; r++) total += time_naive(A, B, C, N);
    double base = total / reps;

    std::cout << "naive ijk baseline: " << std::fixed << std::setprecision(4)
              << base << " s\n" << std::endl;

    int sizes[5] = {2, 4, 8, 16, 32};
    double bestSp = 0.0, worstSp = 1e18, gridBest = 0.0;
    int bBi = 0, bBj = 0, bBk = 0, wBi = 0, wBj = 0, wBk = 0, gBi = 8, gBj = 8;

    for (int a = 0; a < 5; a++) {
        for (int b = 0; b < 5; b++) {
            int Bi = sizes[a], Bj = sizes[b], Bk = 8;
            double sp = run_config(A, B, C, Bi, Bj, Bk, N, reps, base);
            if (sp > bestSp)  { bestSp = sp;  bBi = Bi; bBj = Bj; bBk = Bk; }
            if (sp < worstSp) { worstSp = sp; wBi = Bi; wBj = Bj; wBk = Bk; }
            if (sp > gridBest) { gridBest = sp; gBi = Bi; gBj = Bj; }
        }
    }

    std::cout << std::endl;

    int strip[4] = {2, 4, 16, 32};
    for (int s = 0; s < 4; s++) {
        double sp = run_config(A, B, C, gBi, gBj, strip[s], N, reps, base);
        if (sp > bestSp)  { bestSp = sp;  bBi = gBi; bBj = gBj; bBk = strip[s]; }
        if (sp < worstSp) { worstSp = sp; wBi = gBi; wBj = gBj; wBk = strip[s]; }
    }

    std::cout << "\nBEST   Bi=" << bBi << " Bj=" << bBj << " Bk=" << bBk
              << "  speedup " << std::setprecision(3) << bestSp << "x" << std::endl;
    std::cout << "WORST  Bi=" << wBi << " Bj=" << wBj << " Bk=" << wBk
              << "  speedup " << std::setprecision(3) << worstSp << "x" << std::endl;
}


int main() {

    int N = 2048;
    bool testCorrectNess = false;
    N = testCorrectNess ? 8 : N;
    int total_N = N*N;
    vd A(total_N, 1.0);
    vd B(total_N, 2.0);
    vd C(total_N, 0.0);


    if(!testCorrectNess){  
        random_device rd;
        mt19937 gen(rd());
        uniform_real_distribution<double> distrb(1, 100);

        for( int i = 0; i<total_N; i++){
            A[i] = distrb(gen);
            B[i] = distrb(gen);
        }
    }

    run_analysis(A, B, C, N);

    return 0;
}