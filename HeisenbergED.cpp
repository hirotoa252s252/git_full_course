#include <iostream>
#include <iomanip>
#include <cmath>
#include <mkl.h>
#include <vector>
#include <fstream>
#include <string>
#include <filesystem>

using namespace std;

struct Hdata{
    int downspin_number;
    double eigenvalue;
    vector<double> eigenvector; 
};

/****プロトタイプ宣言****/
bool is_same_spin(int state, int site1, int site2);
int get_index(const vector<int>& bit_list, int state);
vector<double> Householder(vector<double>& H);
void print_matrix(const vector<double>& M);
double calculate_partition_function(const vector<Hdata>& storage, double temperature);
double calculate_specific_heat(const vector<Hdata>& storage, double temperature, int site_number);
double calculate_magnetic_susceptibility(const vector<Hdata>& storage, double temperature, int site_number);
void physical_quantity_fileoutput(int site_number, double temperature, double physical_quantity1, double physical_quantity2, const string& filename = "phisical_quantity.dat", const string& subdir = "result");
//bugとり用
void print_storage(const std::vector<Hdata>& storage);



int main(){
    int site_number = 14;
    double J = 1.0;
    int singledim = 2;
    int alldim = pow(singledim, site_number);
    for(double temperature = 0.4; temperature < 0.5 + 1e-8; temperature += 0.05){
        cout << "temperature = " << temperature << endl;
        
        vector<Hdata> storage;
        for(int target_downspin_number=0; target_downspin_number <= site_number/2; target_downspin_number++){
            cout << "target_downspin_number = "<<target_downspin_number <<endl;

            vector<int> target_states;
            for(int state = 0; state < alldim; state++){
                if(__builtin_popcount(state) == target_downspin_number){
                    target_states.emplace_back(state);
                }
            }

            int targetHdim = target_states.size();
            vector<double> targetH(targetHdim*targetHdim, 0.0);
            //対角成分
            for(int col_index = 0; col_index < targetHdim; col_index++){
                int ket = target_states[col_index];
                int row_index = col_index;
                for(int site_index = 0; site_index < site_number-1; site_index++){
                    if(is_same_spin(ket, site_index, site_index + 1)){
                        targetH.at(row_index*targetHdim + col_index) +=  0.25 * J;//隣り合うスピンが平行ならJ/4
                    }else{
                        targetH.at(row_index*targetHdim + col_index) += -0.25 * J;//隣り合うスピンが反平行なら-J/4
                    }
                }
                //周期境界条件
                if(is_same_spin(ket, 0, site_number-1)){
                    targetH.at(row_index*targetHdim + col_index) +=  0.25 * J;
                }else{
                    targetH.at(row_index*targetHdim + col_index) += -0.25 * J;
                }

            }
            //非対角成分
            for(int col_index = 0; col_index < targetHdim; col_index++){
                int ket = target_states[col_index];
                for(int site_index = 0; site_index < site_number-1; site_index++){
                    if(!is_same_spin(ket, site_index, site_index + 1)){//隣接するサイトのスピンが異なるときのみHに値を格納.0.5*S-S+か0.5S+S-のどちらかしか寄与しない。
                        int bra = ket;
                        bra = bra ^ (1 << site_index);       //site_index番目のスピンを反転
                        bra = bra ^ (1 << (site_index + 1)); //site_index+1番目のスピンを反転                
                        int row_index = get_index(target_states, bra); 
                        targetH.at(row_index * targetHdim + col_index) += 0.5 * J;
                    }
                }
                //周期境界条件
                if(!is_same_spin(ket, 0, site_number-1)){
                    int bra = ket;
                    bra = bra ^ (1 << 0);       //site_index番目のスピンを反転
                    bra = bra ^ (1 << (site_number-1)); //site_index+1番目のスピンを反転                
                    int row_index = get_index(target_states, bra); 
                    targetH.at(row_index * targetHdim + col_index) += 0.5 * J;
                }
            }

            vector<double> eigenvalues = Householder(targetH);//対角化
            //storageにデータを格納
            for(int col_index=0; col_index < targetHdim; col_index++){
                vector<double> eigenvector(targetHdim, 0.0);
                for(int row_index = 0; row_index < targetHdim; row_index++){
                    eigenvector.at(row_index) = targetH.at(col_index * targetHdim + row_index);
                }
                Hdata dataset = {target_downspin_number, eigenvalues[col_index], eigenvector};
                storage.push_back(dataset);
            }
        }

        //物理量計算
        double Cv = calculate_specific_heat(storage, temperature, site_number);
        double xi = calculate_magnetic_susceptibility(storage, temperature, site_number);
        cout << "比熱" << Cv <<endl;
        cout << "磁化率" << xi <<endl;
        physical_quantity_fileoutput(site_number, temperature, Cv, xi);
    }
}

//Householderで対角化
vector<double> Householder(vector<double>& H){
    int dim = sqrt(H.size());
    int info = 0;
    int lda = dim;
    vector<double> eigenvalues(dim);
    info = LAPACKE_dsyev(LAPACK_COL_MAJOR,'V','U',dim,H.data(),lda,eigenvalues.data());
    if(info > 0){
        cout<<"対角化失敗"<<"\n"<<endl;
        exit(1);
    }
    return eigenvalues;
}

//2つのサイトのスピンが同じか判定する関数
bool is_same_spin(int state, int site1, int site2){
    int spin1 = (state >> site1) & 1;
    int spin2 = (state >> site2) & 1;
    return spin1 == spin2;
}

//bit_listの何番目がstateか調べる関数
int get_index(const vector<int>& bit_list, int state){
    int size = bit_list.size();
    for(int i=0; i<size; i++){
        if(state == bit_list[i]){
            return i;
        }
    }
    return -1;//見つからなかったとき
}

//行列を表示させる関数
void print_matrix(const vector<double>& M){
    int dim = sqrt(M.size());
    for (int i=0; i<dim; i++){
        for(int j=0; j<dim; j++){
            cout << M[i*dim+j] << " ";
        }
        cout << endl;
    }
}

//分配関数
double calculate_partition_function(const vector<Hdata>& storage, double temperature) {
    double Z = 0.0;
    for (const auto& dataset : storage) {
        double boltzmann_factor = exp(-dataset.eigenvalue /temperature);
        Z += boltzmann_factor;
    }
    return Z;
}

//比熱
double calculate_specific_heat(const vector<Hdata>& storage, double temperature, int site_number) {
    double Z = 0.0;
    double E_avg = 0.0;
    double E2_avg = 0.0;

    for (const auto& dataset : storage) {
        if(dataset.downspin_number == site_number/2){              //対称性を考慮
            double E = dataset.eigenvalue;
            double boltzmann = exp(-E / temperature);
            Z += boltzmann;
            E_avg += E * boltzmann;
            E2_avg += E * E * boltzmann;
        }
        else{
            double E = dataset.eigenvalue;
            double boltzmann = exp(-E / temperature);
            Z += 2 * boltzmann;                                    //対称性から２倍
            E_avg += 2 * E * boltzmann;
            E2_avg += 2* E * E * boltzmann;
        }
    }
    E_avg /= Z;
    E2_avg /= Z;
    double Cv = (E2_avg - E_avg * E_avg) / (temperature * temperature);
    return Cv;
}

//磁化率
double calculate_magnetic_susceptibility(const vector<Hdata>& storage, double temperature, int site_number){
    double Z = 0.0;
    double M_avg = 0.0;
    double M2_avg = 0.0;

    for (const auto& dataset : storage) {
        if(dataset.downspin_number == site_number/2){
            double E = dataset.eigenvalue;
            double M = 0.5*((site_number-dataset.downspin_number)-dataset.downspin_number); // スピンを磁化とみなす
            double boltzmann = exp(-E /temperature);
            Z += boltzmann;
            M_avg += M * boltzmann;
            M2_avg += M * M * boltzmann;
        }else{
            double E = dataset.eigenvalue;
            double M1 = 0.5*((site_number-dataset.downspin_number)-dataset.downspin_number); // スピンを磁化とみなす
            double M2 = -M1; // 対称性を考慮
            double boltzmann = exp(-E / temperature);
            Z += 2*boltzmann;
            M_avg += (M1 + M2)* boltzmann;
            M2_avg += ((M1*M1)+(M2*M2)) * boltzmann;
        }
    }

    M_avg /= Z;
    M2_avg /= Z;

    double chi = (M2_avg - M_avg * M_avg) / temperature;
    return chi;
}

//物理量ファイル出力する関数
//Lanczos法にかかった時間をファイル出力する関数
void physical_quantity_fileoutput(int site_number, double temperature, double physical_quantity1, double physical_quantity2, const string& filename, const string& subdir){
    // 出力ディレクトリ作成（存在しない場合）
    filesystem::path dir = filesystem::current_path() / subdir;
    filesystem::create_directories(dir);

    // フルパスのファイル名を作成
    filesystem::path filepath = dir / filename;

    ofstream outFile(filepath, ios::app);
    if (!outFile) {
        throw ios_base::failure("Failed to open file for writing: " + filepath.string());
    }
    outFile << site_number << " "<< temperature << " "<< physical_quantity1<< " " << physical_quantity2 << endl;
    outFile.close();
}






//bugとり用
void print_storage(const std::vector<Hdata>& storage) {
    for (size_t i = 0; i < storage.size(); ++i) {
        std::cout << "Entry " << i << ":\n";
        std::cout << "  Spin: " << storage[i].downspin_number << "\n";
        std::cout << "  Eigenvalue: " << storage[i].eigenvalue << "\n";
        std::cout << "  Eigenvector: [";
        for (size_t j = 0; j < storage[i].eigenvector.size(); ++j) {
            std::cout << storage[i].eigenvector[j];
            if (j < storage[i].eigenvector.size() - 1)
                std::cout << ", ";
        }
        std::cout << "]\n";
    }
}